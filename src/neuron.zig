const std = @import("std");
const bloom_filter = @import("amq/rational_bloom_filter.zig");

pub fn DenseNeuron(
    comptime synapse_num: usize, // number on incoming signals, i.e. number of synapses
    comptime input_length: u16, // byte count of filter. Must be in bytes, not m
    comptime output_params: bloom_filter.Params, // output Bloom filter parameters
    comptime hash_type: type,
    comptime deterministic_random_fn: fn (input: []const u8, salt: hash_type) hash_type, // must be random and deterministic
) type {
    return struct {
        const Self = @This();
        const Synapses = [synapse_num][input_length]u8;
        const SynapseContributions = [synapse_num]f32;
        const SpikeTrain = bloom_filter.RationalBloomFilter(
            output_params,
            hash_type,
            deterministic_random_fn,
        );

        synapses: Synapses,
        synapse_contributions: SynapseContributions,
        spike_train: SpikeTrain,

        pub fn init_random(seed: u64) Self {
            var prng = std.Random.DefaultPrng.init(seed);
            const random = prng.random();
            var synapses: Synapses = undefined;
            for (0..synapse_num) |i| {
                random.bytes(&synapses[i]);
            }
            const zeroed: SynapseContributions = @splat(0.0);
            return .{
                .synapses = synapses,
                .synapse_contributions = zeroed,
                .spike_train = SpikeTrain.init(),
            };
        }

        pub fn init_from_weights(synapses: *const Synapses) Self {
            const zeroed: SynapseContributions = @splat(0.0);
            return .{
                .synapses = synapses.*,
                .synapse_contributions = zeroed,
                .spike_train = SpikeTrain.init(),
            };
        }

        pub fn forward(
            self: *Self,
            receiving_spike_trains: *const [synapse_num][input_length]u8,
            receiving_unit_ids: *const [synapse_num]usize,
            iteration_counter: hash_type,
        ) void {
            const Row = @Vector(input_length, u8);
            const WideCounts = @Vector(input_length, usize);

            self.spike_train.reset();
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
                self.spike_train.insert(
                    synapse_id,
                    synapse_contribution,
                    iteration_counter,
                );

                self.synapse_contributions[i] = synapse_contribution;
            }
        }

        pub fn lateral_update(
            self: *Self,
            receiving_unit_ids: *const [synapse_num]usize, // must be the same as for forward()
            comptime neighborhood: usize, // number of neurons per layer
            neighboring_signal_strengths: [neighborhood]usize, // [neighborhood]popcount(filter)
            neighboring_spike_trains: *const [neighborhood][SpikeTrain.length()]u8,
            self_index: usize, // the index position of this neuron within the neighborhood arrays. Used to ignore its own signal and that of weaker peers.
            learning_rate: u16, // 1/(2^learning_rate), determines push/pull step. Larger learning_rate leads to smaller update steps.
            forget_rate: u16, // must be very significantly larger than learning rate
            iteration_counter: hash_type,
        ) void {
            const filter_length = SpikeTrain.length();
            const Row = @Vector(filter_length, u8);

            var update_mask: [synapse_num]bloom_filter.ContainsResult = undefined; // used to determine if a synapse should be punished or rewarded
            @memset(&update_mask, .not_involved);

            const neuron_strength = neighboring_signal_strengths[self_index];
            const neuron_spike_train: Row = neighboring_spike_trains[self_index]; // better to rely on neighboring_spike_trains rather than self.spike_train.

            for (0..neighborhood) |i| {
                // ignore self
                if (i == self_index) {
                    continue;
                }
                const peer_spike_train: Row = neighboring_spike_trains[i];
                const peer_strength = neighboring_signal_strengths[i];

                // ignore weaker signals
                if (peer_strength < neuron_strength) {
                    continue;
                }

                const signal_intersection: [filter_length]u8 = peer_spike_train & neuron_spike_train;
                const intersection_filter: SpikeTrain = SpikeTrain.init_from(signal_intersection);

                for (0..synapse_num) |j| {
                    const synapse_id = receiving_unit_ids[j];
                    const synapse_id_as_byte = std.mem.asBytes(&synapse_id);
                    const synapse_contribution = self.synapse_contributions[j];
                    const contained = intersection_filter.contains(
                        synapse_id_as_byte,
                        synapse_contribution,
                        iteration_counter,
                    );
                    switch (contained) {
                        .present => update_mask[j] = .present,
                        .absent => update_mask[j] = .absent,
                        .not_involved => {},
                    }
                }
            }
        }
    };
}
