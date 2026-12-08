const std = @import("std");
const bloom_filter = @import("amq/rational_bloom_filter.zig");

fn concatenate(high: usize, low: usize) u128 {
    const bits = @bitSizeOf(usize);

    return (@as(u128, high) << bits) |
        @as(u128, low);
}

pub fn DenseNeuron(
    comptime neuron_id: usize, // must be unique for each neuron
    comptime synapse_num: usize, // number on incoming signals, i.e. number of synapses
    comptime input_length: u16, // the m of the input filter
    comptime output_params: bloom_filter.Params,
    comptime hash_type: type,
    comptime deterministic_random_fn: fn (input: []const u8, salt: hash_type) hash_type, // must be random and deterministic
) type {
    return struct {
        const Self = @This();
        const Synapses = [synapse_num][input_length]u8;
        const SynapseContributions: [synapse_num]f32;
        const SpikeTrain = bloom_filter.RationalBloomFilter(
            output_params,
            hash_type,
            deterministic_random_fn,
        );

        synapses: Synapses,
        synapse_errors: Synapses,
        synapse_contributions: SynapseContributions,
        spike_train: SpikeTrain,
        signal_strength: f32, // intersection / hamming
        neuron_id: usize, // must be unique for each neuron

        pub fn init_random(seed: u64) Self {
            var prng = std.Random.DefaultPrng.init(seed);
            const random = prng.random();
            const zeroed: Synapses = @splat(0);
            var synapses: Synapses = undefined;
            for (0..synapse_num) |i| {
                random.bytes(&synapses[i]);
            }
            return .{
                .synapses = synapses,
                .synapse_errors = zeroed,
                .spike_train = SpikeTrain.init(),
                .signal_strength = 0,
                .neuron_id = neuron_id,
            };
        }

        pub fn init_from_weights(synapses: *const Synapses) Self {
            const zeroed: Synapses = @splat(0);
            return .{
                .synapses = synapses.*,
                .synapse_errors = zeroed,
                .spike_train = SpikeTrain.init(),
                .signal_strength = 0,
                .neuron_id = neuron_id,
            };
        }

        pub fn forward(
            self: *Self,
            inputs: *const [synapse_num][input_length]u8,
            iteration_counter: hash_type,
        ) void {
            const Row = @Vector(input_length, u8);
            const WideCounts = @Vector(input_length, usize);

            var or_total_hamming: usize = 0;
            var and_total_hamming: usize = 0;

            self.spike_train.reset();
            for (0..synapse_num) |i| {
                const input_row: Row = inputs[i];
                const synapse_row: Row = self.synapses[i];

                // TO DO: only used during training. A comptime known train/test struct field is required.
                const xor_distance: Row = input_row ^ synapse_row;
                self.synapse_errors[i] = xor_distance;

                const or_counts: WideCounts = @intCast(@popCount(input_row | synapse_row));
                const and_counts: WideCounts = @intCast(@popCount(input_row & synapse_row));
                const or_distances = @reduce(.Add, or_counts);
                const and_distances = @reduce(.Add, and_counts);
                or_total_hamming += or_distances;
                and_total_hamming += and_distances;

                const synapse_contribution: f32 = if (or_distances == 0)
                    0.0
                else
                    @as(f32, @floatFromInt(and_distances)) /
                        @as(f32, @floatFromInt(or_distances));
                self.synapse_contributions[i] = synapse_contribution;
                const synapse_id_int = concatenate(self.neuron_id, i);
                const synapse_id = std.mem.asBytes(&synapse_id_int);
                self.spike_train.insert(
                    synapse_id,
                    synapse_contribution,
                    iteration_counter,
                );
            }

            self.signal_strength = if (or_total_hamming == 0)
                0.0
            else
                @as(f32, @floatFromInt(and_total_hamming)) /
                    @as(f32, @floatFromInt(or_total_hamming));
        }

        pub fn lateral_update(
            self: *Self,
            comptime cluster_size: usize, // number of neurons per layer
            cluster_spike_trains: *const [cluster_size][SpikeTrain.length()]u8, // must be sorted according to cluster_signal_strengths, in decreasing order.
            cluster_signal_strengths: [cluster_size][SpikeTrain.length()]f32, // must be sorted in decreasing order.
            self_index: usize, // the index position of this neuron within the sorted cluster arrays. Used to ignore its own signal and that of weaker peers.
            learning_rate: f32,
            iteration_counter: hash_type,
        ) void {
            var negative_mask: Synapses = @splat(0);
            for (0..self_index) |i| {
                const neighboring_spike_train = cluster_spike_trains[i];
                const neighboring_signal_strength = cluster_signal_strengths[i];

                const signal_intersection = neighboring_spike_train & self.spike_train;
                const intersection_filter: SpikeTrain = SpikeTrain.init_from(signal_intersection);
                for (0..synapse_num) |j| {
                    const synapse_id_int = concatenate(self.neuron_id, j);
                    const synapse_id = std.mem.asBytes(&synapse_id_int);
                    const synapse_contribution = self.synapse_contributions[j];
                    const contained = intersection_filter.contains(
                        synapse_id,
                        synapse_contribution,
                        iteration_counter,
                    );
                    if (contained) {}
                }
            }
        }
    };
}
