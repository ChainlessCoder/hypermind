const std = @import("std");
const bloom_filter = @import("amq/rational_bloom_filter.zig");

// creates the masks for learning / forgetting
fn lf_mask(
    comptime length: usize,
    salt: u64,
    power_of: usize,
) [length]u8 {
    const Mask = @Vector(length, u8);
    if (power_of == 1) {
        return @splat(0);
    }

    var result: Mask = @splat(0xff);

    var prng = std.Random.DefaultPrng.init(salt);
    const random = prng.random();
    var random_bytes: [length]u8 = undefined;

    for (0..(power_of - 1)) |_| {
        random.bytes(&random_bytes);

        const random_mask: Mask = random_bytes;
        result = result & random_mask;
    }

    return result;
}

pub fn DenseNeuron(
    comptime synapse_num: usize, // number on incoming signals, i.e. number of synapses
    comptime input_length: u16, // byte count of filter. Must be in bytes, not m
    comptime output_params: bloom_filter.Params, // output Bloom filter parameters
    comptime hash_type: type,
    comptime deterministic_random_fn: fn (input: []const u8, salt: hash_type) hash_type, // must be random and deterministic
) type {
    return struct {
        const Self = @This();
        pub const Synapses = [synapse_num][input_length]u8;
        pub const SynapseContributions = [synapse_num]f32;
        pub const SpikeTrain = bloom_filter.RationalBloomFilter(
            output_params,
            hash_type,
            deterministic_random_fn,
        );

        synapses: Synapses,

        pub fn init_random(seed: u64) Self {
            var prng = std.Random.DefaultPrng.init(seed);
            const random = prng.random();
            var synapses: Synapses = undefined;
            for (0..synapse_num) |i| {
                random.bytes(&synapses[i]);
            }
            return .{
                .synapses = synapses,
            };
        }

        pub fn init_from_weights(synapses: *const Synapses) Self {
            return .{
                .synapses = synapses.*,
            };
        }

        pub fn forward(
            self: *Self,
            receiving_spike_trains: *const [synapse_num][input_length]u8,
            receiving_unit_ids: *const [synapse_num]usize,
            iteration_counter: hash_type,
            synapse_contributions: *SynapseContributions, // output buffer
            spike_train: *SpikeTrain, // output buffer
        ) void {
            const Row = @Vector(input_length, u8);
            const WideCounts = @Vector(input_length, usize);

            spike_train.reset();
            for (0..synapse_num) |i| {
                const input_id: usize = receiving_unit_ids[i];
                const input_row: Row = receiving_spike_trains[i];
                const synapse_row: Row = self.synapses[i];

                const or_counts: WideCounts = @intCast(@popCount(input_row | synapse_row));
                const and_counts: WideCounts = @intCast(@popCount(input_row & synapse_row));
                const or_distances = @reduce(.Add, or_counts);
                const and_distances = @reduce(.Add, and_counts);

                const synapse_contribution: f32 = if (or_distances == 0)
                    0.0
                else
                    @as(f32, @floatFromInt(and_distances)) /
                        @as(f32, @floatFromInt(or_distances));

                const synapse_id = std.mem.asBytes(&input_id);
                spike_train.insert(
                    synapse_id,
                    synapse_contribution,
                    iteration_counter,
                );

                synapse_contributions[i] = synapse_contribution;
            }
        }

        pub fn gather(
            synapse_contributions: *const SynapseContributions,
            receiving_unit_ids: *const [synapse_num]usize, // must be the same as for forward()
            iteration_counter: hash_type, // must be the same as for forward()
            comptime neighborhood: usize, // number of neurons per layer
            neighboring_signal_strengths: *const [neighborhood]usize, // [neighborhood]popcount(filter)
            neighboring_spike_trains: *const [neighborhood][SpikeTrain.length()]u8,
            self_index: usize, // the index position of this neuron within the neighborhood arrays. Used to ignore its own signal and that of weaker peers.
            update_mask: *[synapse_num]bloom_filter.ContainsResult, // output
        ) void {
            const filter_length = SpikeTrain.length();
            const ORow = @Vector(filter_length, u8);

            @memset(update_mask, .not_involved);
            var has_processed_peer = false;

            const neuron_strength = neighboring_signal_strengths[self_index];
            const neuron_spike_train: ORow = neighboring_spike_trains[self_index]; // better to rely on neighboring_spike_trains rather than self.spike_train.

            for (0..neighborhood) |i| {
                // ignore self
                if (i == self_index) {
                    continue;
                }
                const peer_spike_train: ORow = neighboring_spike_trains[i];
                const peer_strength = neighboring_signal_strengths[i];

                // ignore weaker signals
                if (peer_strength < neuron_strength) {
                    continue;
                }

                const signal_intersection: [filter_length]u8 = peer_spike_train & neuron_spike_train;
                const intersection_filter: SpikeTrain = SpikeTrain.init_from(signal_intersection);

                for (0..synapse_num) |j| {
                    if (has_processed_peer and update_mask[j] != .absent) {
                        continue;
                    }
                    const synapse_id = receiving_unit_ids[j];
                    const synapse_id_as_byte = std.mem.asBytes(&synapse_id);
                    const synapse_contribution = synapse_contributions[j];
                    update_mask[j] = intersection_filter.contains(
                        synapse_id_as_byte,
                        synapse_contribution,
                        iteration_counter,
                    );
                }
                has_processed_peer = true;
            }
        }

        pub fn update(
            self: *Self,
            receiving_spike_trains: *const [synapse_num][input_length]u8,
            iteration_counter: hash_type, // must be the same as for forward()
            neuron_id: usize, // the unique ID of the neuron, determined on a layer basis.
            update_mask: *const [synapse_num]bloom_filter.ContainsResult,
            learning_rate: usize, // 1 / 2^(learning_rate - 1), determines push/pull step. Larger learning_rate leads to smaller update steps.
            forget_rate: usize, // 1 / 2^(forget_rate - 1), must be very significantly larger than learning rate
        ) void {
            const IRow = @Vector(input_length, u8);
            for (0..synapse_num) |i| {
                const inp: [3]u64 = .{
                    @as(u64, @intCast(iteration_counter)),
                    @as(u64, @intCast(i)),
                    @as(u64, @intCast(neuron_id)),
                };
                const salt = deterministic_random_fn(
                    std.mem.asBytes(&inp),
                    0,
                );

                const input: IRow = receiving_spike_trains[i];
                const synapse: IRow = self.synapses[i];
                const action: bloom_filter.ContainsResult = update_mask[i];

                const signal_intersection: IRow = input & synapse;

                switch (action) {
                    .present => {
                        const learning_mask = lf_mask(input_length, salt, learning_rate);
                        self.synapses[i] = synapse ^ (signal_intersection & learning_mask);
                    },
                    .absent => {
                        const learning_mask = lf_mask(input_length, salt, learning_rate);
                        const candidate_positions = input ^ signal_intersection;
                        self.synapses[i] = synapse ^ (candidate_positions & learning_mask);
                    },
                    .not_involved => {
                        const forget_mask = lf_mask(input_length, salt, forget_rate);
                        const candidate_positions = synapse ^ signal_intersection;
                        self.synapses[i] = synapse ^ (candidate_positions & forget_mask);
                    },
                }
            }
        }
    };
}
