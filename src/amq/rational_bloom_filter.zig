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

fn get_k(comptime m: usize, comptime n: usize) struct { k: u8, remainder: f32 } {
    // note: k can be zero on purpose
    const ln2: f32 = @log(2.0);
    const m_float: f32 = @floatFromInt(m);
    const n_float: f32 = @floatFromInt(n);
    const h: f32 = (m_float / n_float) * ln2;
    const k: u8 = @intFromFloat(@floor(h));
    return .{
        .k = k,
        .remainder = h - @as(f32, @floatFromInt(k)),
    };
}

fn get_fpr(comptime m: usize, comptime n: usize) f32 {
    const raw_k = get_k(m, n);
    const fpr: f32 = @exp2(-(@as(f32, raw_k.k) + raw_k.remainder));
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

const Params = struct {
    fpr: f32, // more than enough precision
    remainder: f32, // used for k
    m: u16, // no need to support more than 2^16 at this stage
    n: u16, // no need to support more than 2^16 at this stage
    k: u8, // max 256 hashes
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
        const raw_k = get_k(resolved_m, n.?);
        params = .{
            .m = resolved_m,
            .n = n.?,
            .k = raw_k.k,
            .remainder = raw_k.remainder,
            .fpr = get_fpr(resolved_m, n.?),
        };
    }
    if (m != null and fpr != null) {
        const resolved_m = round_m_up_to_bytes(m.?);
        const resolved_n = get_n(resolved_m, fpr.?);
        const raw_k = get_k(resolved_m, resolved_n);
        params = .{
            .m = resolved_m,
            .n = resolved_n,
            .k = raw_k.k,
            .remainder = raw_k.remainder,
            .fpr = get_fpr(resolved_m, resolved_n),
        };
    }
    if (n != null and fpr != null) {
        const resolved_m = get_m(n.?, fpr.?);
        const raw_k = get_k(resolved_m, n.?);
        params = .{
            .m = resolved_m,
            .n = n.?,
            .k = raw_k.k,
            .remainder = raw_k.remainder,
            .fpr = get_fpr(resolved_m, n.?),
        };
    }

    return params;
}

pub fn RationalBloomFilter(
    comptime params: Params,
    comptime item_T: type,
    comptime hash_T: type,
    comptime hash_fn: fn (item: item_T, salt: hash_T) hash_T,
    comptime deterministic_random_fn: fn (item: item_T) f32, // used for the remainder of the rational bloom filter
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

    return struct {
        const Self = @This();

        filter: [bytes]u8,

        pub fn init() Self {
            const zeroed: [bytes]u8 = @splat(0);
            return .{ .filter = zeroed };
        }

        pub fn insert(
            self: *Self,
            item: item_T,
        ) void {
            var hash_count = @as(usize, params.k);
            if (deterministic_random_fn(item) < params.remainder) {
                hash_count += 1;
            }
            var hash = hash_fn(item, 31); // just because
            for (0..hash_count) |_| {
                hash = hash_fn(item, hash);
                const bit_index: u16 = @intCast(hash % @as(hash_T, params.m));
                const byte_index = bit_index / 8;
                const bit_offset: u3 = @intCast(bit_index % 8);
                const mask: u8 = @as(u8, 1) << bit_offset;
                self.filter[byte_index] |= mask;
            }
        }

        pub fn contains(
            self: *const Self,
            item: item_T,
        ) bool {
            var hash_count = @as(usize, params.k);
            if (deterministic_random_fn(item) < params.remainder) {
                hash_count += 1;
            }
            if (hash_count == 0) {
                return false;
            }
            var hash = hash_fn(item, 31); // must be the same as for insert
            for (0..hash_count) |_| {
                hash = hash_fn(item, hash);
                const bit_index: u16 = @intCast(hash % @as(hash_T, params.m));
                const byte_index = bit_index / 8;
                const bit_offset: u3 = @intCast(bit_index % 8);
                const mask: u8 = @as(u8, 1) << bit_offset;
                if ((self.filter[byte_index] & mask) == 0) {
                    return false;
                }
            }
            return true;
        }
    };
}
