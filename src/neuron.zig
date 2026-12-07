const std = @import("std");
const bloom_filter = @import("amq/rational_bloom_filter.zig");

fn concatenate(high: usize, low: usize) u128 {
    const bits = @bitSizeOf(usize);

    return (@as(u128, high) << bits) |
        @as(u128, low);
}

pub fn Neuron(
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
        const SpikeTrain = bloom_filter.RationalBloomFilter(
            output_params,
            hash_type,
            deterministic_random_fn,
        );

        synapses: Synapses,
        spike_train: SpikeTrain,
        signal_strength: f32, // intersection / hamming
        neuron_id: usize, // must be unique for each neuron

        pub fn init_random(seed: u64) Self {
            var prng = std.Random.DefaultPrng.init(seed);
            const random = prng.random();

            var synapse_arr: [synapse_num][input_length]u8 = undefined;
            for (0..synapse_num) |i| {
                random.bytes(&synapse_arr[i]);
            }
            return .{
                .synapses = synapse_arr,
                .spike_train = SpikeTrain.init(),
                .signal_strength = 0,
                .neuron_id = neuron_id,
            };
        }

        pub fn init_from_weights(synapses: *const Synapses) Self {
            return .{
                .synapses = synapses.*,
                .spike_train = SpikeTrain.init(),
                .signal_strength = 0,
                .neuron_id = neuron_id,
            };
        }

        pub fn forward(
            self: *Self,
            inputs: *const [synapse_num][input_length]u8,
        ) void {
            const Row = @Vector(input_length, u8);
            const WideCounts = @Vector(input_length, usize);

            var or_total_hamming: usize = 0;
            var and_total_hamming: usize = 0;

            self.spike_train.reset();
            for (0..synapse_num) |i| {
                const input_row: Row = inputs[i];
                const synapse_row: Row = self.synapses[i];

                const or_counts: WideCounts = @intCast(@popCount(input_row | synapse_row));
                const and_counts: WideCounts = @intCast(@popCount(input_row & synapse_row));

                const or_distances = @reduce(.Add, or_counts);
                const and_distances = @reduce(.Add, and_counts);

                or_total_hamming += or_distances[i];
                and_total_hamming += and_distances[i];

                const synapse_contribution = @as(f32, and_distances) / @as(f32, or_distances);
                const synapse_id = std.mem.asBytes(&concatenate(self.neuron_id, i));
                self.spike_train.insert(synapse_id, synapse_contribution);
            }

            self.signal_strength = @as(f32, and_total_hamming) / @as(f32, or_total_hamming);
        }
    };
}
