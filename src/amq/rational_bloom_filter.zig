const std = @import("std");
const Allocator = std.mem.Allocator;

fn check(comptime m: ?usize, comptime n: ?usize, comptime fpr: ?f64) void {
    const supplied: usize =
        @as(usize, @intFromBool(m != null)) +
        @as(usize, @intFromBool(n != null)) +
        @as(usize, @intFromBool(fpr != null));

    if (supplied != 2) {
        @compileError("Provide exactly two of m, n, and fpr");
    }
    if (m) |value| {
        if (value == 0) @compileError("m must be greater than zero");
    }
    if (n) |value| {
        if (value == 0) @compileError("n must be greater than zero");
    }
    if (fpr) |value| {
        if (!(value > 0.0 and value < 1.0))
            @compileError("fpr must be between 0 and 1");
    }
}

fn round_m_up_to_bytes(comptime m: usize) usize {
    return ((m + 7) / 8) * 8;
}

fn get_k(comptime m: usize, comptime n: usize) f32 {
    // note: k can be zero on purpose
    const ln2: f32 = @log(2.0);
    const m_float: f32 = @floatFromInt(m);
    const n_float: f32 = @floatFromInt(n);
    return (m_float / n_float) * ln2;
}

fn get_fpr(comptime m: usize, comptime n: usize) f32 {
    const k = get_k(m, n);
    const fpr: f32 = @exp2(-k);
    if (!(fpr > 0.0 and fpr < 1.0)) {
        @compileError("fpr must be between 0 and 1");
    }
    return fpr;
}

fn get_n(comptime m: u16, comptime fpr: f32) u16 {
    const target_k: f32 = -@log2(fpr);
    const ln2: f32 = @log(2.0);
    const n: f32 = @floor(
        @as(f32, @floatFromInt(m)) * ln2 / target_k,
    );
    if (n == 0.0) {
        @compileError("n must be greater than zero");
    }
    return @intFromFloat(n);
}

fn get_m(comptime n: u16, comptime fpr: f32) u16 {
    const target_k: f32 = -@log2(fpr);
    const ln2: f32 = @log(2.0);
    const result = @ceil(
        @as(f32, @floatFromInt(n)) * target_k / ln2,
    );
    const bits: u16 = @intFromFloat(result);
    const m: u16 = round_m_up_to_bytes(bits);

    if (m == 0) {
        @compileError("m must be greater than zero");
    }

    return m;
}

pub const Params = struct {
    fpr: f32, // more than enough precision
    m: u16, // no need to support more than 2^16 at this stage
    n: u16, // no need to support more than 2^16 at this stage
    k: f32,
};

fn compute_params(
    comptime m: ?u16,
    comptime n: ?u16,
    comptime fpr: ?f32,
) Params {
    check(m, n, fpr);
    var params: Params = undefined;
    if (m != null and n != null) {
        const resolved_m = round_m_up_to_bytes(m.?);
        params = .{
            .m = resolved_m,
            .n = n.?,
            .k = get_k(resolved_m, n.?),
            .fpr = get_fpr(resolved_m, n.?),
        };
    }
    if (m != null and fpr != null) {
        const resolved_m = round_m_up_to_bytes(m.?);
        const resolved_n = get_n(resolved_m, fpr.?);
        params = .{
            .m = resolved_m,
            .n = resolved_n,
            .k = get_k(resolved_m, resolved_n),
            .fpr = get_fpr(resolved_m, resolved_n),
        };
    }
    if (n != null and fpr != null) {
        const resolved_m = get_m(n.?, fpr.?);
        params = .{
            .m = resolved_m,
            .n = n.?,
            .k = get_k(resolved_m, n.?),
            .fpr = get_fpr(resolved_m, n.?),
        };
    }

    return params;
}

pub const ContainsResult = enum(u2) {
    absent,
    present,
    not_involved,
};

pub fn RationalBloomFilter(
    comptime params: Params,
    comptime hash_T: type,
    comptime deterministic_random_fn: fn (item: []const u8, salt: hash_T) hash_T, // must be random and deterministic
) type {
    switch (@typeInfo(hash_T)) {
        .int => |info| {
            if (info.signedness != .unsigned) {
                @compileError("hash_T must be an unsigned integer");
            }

            if (params.m > std.math.maxInt(hash_T)) {
                @compileError("hash_T must be able to represent params.m");
            }
        },
        else => {
            @compileError("hash_T must be an unsigned integer");
        },
    }

    const bytes = params.m / 8;
    const max_hash: f32 = @floatFromInt(std.math.maxInt(hash_T));

    return struct {
        const Self = @This();

        filter: [bytes]u8,

        pub fn init() Self {
            const zeroed: [bytes]u8 = @splat(0);
            return .{ .filter = zeroed };
        }

        pub fn init_from(arr: [bytes]u8) Self {
            return .{ .filter = arr };
        }

        pub fn insert(
            self: *Self,
            item: []const u8,
            contribution: f32, // my own addition to the rational bloom filter logic.
            iteration_counter: hash_T, // number of times forward() is called
        ) void {
            const adjusted_k = params.k * contribution;
            var k: u8 = @intFromFloat(@floor(adjusted_k));

            const fractional_k = adjusted_k - @as(f32, @floatFromInt(k));
            const activation_threshold: hash_T = @intFromFloat(
                fractional_k * max_hash,
            );
            if (deterministic_random_fn(item, iteration_counter) < activation_threshold) {
                k += 1;
            }
            var hash = deterministic_random_fn(item, 31); // just because
            for (0..k) |_| {
                hash = deterministic_random_fn(item, hash);
                const bit_index: u16 = @intCast(hash % @as(hash_T, params.m));
                const byte_index = bit_index / 8;
                const bit_offset: u3 = @intCast(bit_index % 8);
                const mask: u8 = @as(u8, 1) << bit_offset;
                self.filter[byte_index] |= mask;
            }
        }

        pub fn contains(
            self: *const Self,
            item: []const u8,
            contribution: f32, // my own addition to the rational bloom filter logic.
            iteration_counter: hash_T, // number of times forward() is called
        ) ContainsResult {
            const adjusted_k = params.k * contribution;
            var k: u8 = @intFromFloat(@floor(adjusted_k));

            const fractional_k = adjusted_k - @as(f32, @floatFromInt(k));
            const activation_threshold: hash_T = @intFromFloat(
                fractional_k * max_hash,
            );
            if (deterministic_random_fn(item, iteration_counter) < activation_threshold) {
                k += 1;
            }
            if (k == 0) {
                return .not_involved;
            }
            var hash = deterministic_random_fn(item, 31); // just because
            for (0..k) |_| {
                hash = deterministic_random_fn(item, hash);
                const bit_index: u16 = @intCast(hash % @as(hash_T, params.m));
                const byte_index = bit_index / 8;
                const bit_offset: u3 = @intCast(bit_index % 8);
                const mask: u8 = @as(u8, 1) << bit_offset;
                if ((self.filter[byte_index] & mask) == 0) {
                    return .absent;
                }
            }

            return .present;
        }

        pub fn reset(self: *Self) void {
            const zeroed: [bytes]u8 = @splat(0);
            self.filter = zeroed;
        }

        pub fn length() u16 {
            return bytes;
        }
    };
}
