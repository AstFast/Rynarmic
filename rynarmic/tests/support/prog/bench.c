/* Benchmark kernels that are really compiled (arm-none-eabi-gcc, ARMv5TEJ).
 *
 * No libc and no OS: pure computation only; the return value is the checksum.
 * Expected values are recomputed in Rust by tests/compiled_workload.rs.
 */

typedef unsigned int u32;
typedef unsigned char u8;

__attribute__((noinline)) static u32 mix32(u32 x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

__attribute__((noinline)) static u32 kern_div(u32 rounds, u32 seed) {
    u32 acc = seed;
    for (u32 i = 1; i <= rounds; i++) {
        acc += 0xFFFF0000u / (i | 1);
        acc ^= acc >> 3;
        if (acc & 1) {
            acc += 0x9E3779B9u;
        } else {
            acc -= 0x7F4A7C15u;
        }
    }
    return acc;
}

__attribute__((noinline)) static u32 kern_copy(u32 *dst, const u32 *src, u32 words) {
    u32 sum = 0;
    for (u32 i = 0; i < words; i++) {
        dst[i] = src[i] + i;
        sum += dst[i];
    }
    return sum;
}

__attribute__((noinline)) static u32 step(u32 x) {
    return (x << 1) ^ (x >> 3) ^ 0x1234u;
}

__attribute__((noinline)) static u32 kern_call(u32 rounds, u32 seed) {
    u32 acc = seed;
    for (u32 i = 0; i < rounds; i++) {
        acc = step(acc + i);
    }
    return acc;
}

__attribute__((noinline)) static u32 kern_mix(u32 *buf, u32 words, u32 rounds) {
    u32 acc = 0x12345678u;
    for (u32 r = 0; r < rounds; r++) {
        for (u32 i = 0; i < words; i++) {
            u32 x = buf[i] ^ (r * 0x9E3779B9u + i * 0x85EBCA6Bu);
            x = mix32(x + acc);
            if ((x ^ (x >> 7)) & 3u) {
                acc += x ^ (acc << 5);
            } else {
                acc ^= x + (acc >> 3);
            }
            if ((i & 15u) == 0) {
                acc += 0xFFFFFFFFu / ((x & 0xFFu) | 1u);
            }
            buf[i] = x;
        }
    }
    return acc ^ mix32(buf[words - 1]);
}

static const u32 state_table[16] = {
    0x243F6A88u, 0x85A308D3u, 0x13198A2Eu, 0x03707344u,
    0xA4093822u, 0x299F31D0u, 0x082EFA98u, 0xEC4E6C89u,
    0x452821E6u, 0x38D01377u, 0xBE5466CFu, 0x34E90C6Cu,
    0xC0AC29B7u, 0xC97C50DDu, 0x3F84D5B5u, 0xB5470917u,
};

__attribute__((noinline)) static u32 kern_state(u32 *buf, u32 words, u32 rounds) {
    u32 acc = 0xC001D00Du;
    u32 state = 3;
    for (u32 r = 0; r < rounds; r++) {
        state = (state * 5u + 3u) & 15u;
        for (u32 i = 0; i < words; i++) {
            u32 x = buf[i];
            switch (state & 7u) {
            case 0:
                acc += x ^ state_table[i & 15u];
                state = (state + 1u) & 15u;
                break;
            case 1:
                acc = (acc << 3) | (acc >> 29);
                acc ^= x + 0x9E3779B9u;
                state = (state + 7u) & 15u;
                break;
            case 2:
                if (x & 0x8000u) {
                    acc -= x >> 1;
                } else {
                    acc += x << 2;
                }
                state = (state + 3u) & 15u;
                break;
            case 3:
                acc ^= mix32(x ^ state);
                state = (state + 11u) & 15u;
                break;
            case 4:
                acc += (x & 0xFFFFu) * (state + 1u);
                state = (state + 5u) & 15u;
                break;
            case 5:
                acc ^= x >> (state & 31u);
                state = (state + 13u) & 15u;
                break;
            case 6:
                acc += buf[(i + (state & 3u)) & (words - 1u)];
                state = (state + 9u) & 15u;
                break;
            default:
                acc -= mix32(x + state);
                state = (state + 15u) & 15u;
                break;
            }
            buf[i] = acc ^ x;
        }
    }
    return acc ^ state;
}

__attribute__((noinline)) static u32 mix_tree(u32 n, u32 x) {
    if (n == 0) {
        return mix32(x);
    }
    u32 a = mix_tree(n - 1, x + 0x9E3779B9u);
    u32 b = mix_tree(n - 1, x ^ (n * 0x85EBCA6Bu));
    if (n & 1u) {
        return a + (a ^ (b >> 1));
    }
    return (a - b) + (b ^ (a << 1));
}

__attribute__((noinline)) static u32 kern_recursive(u32 depth, u32 seed) {
    return mix_tree(depth, seed) ^ 0xD1B54A35u;
}

__attribute__((noinline)) static u32 kern_stride(u32 *buf, u32 words, u32 rounds) {
    u32 acc = 0x6C8E9CF5u;
    for (u32 r = 0; r < rounds; r++) {
        for (u32 i = 0; i < words; i += 4) {
            u32 a = buf[i];
            u32 b = buf[(i + 1u) & (words - 1u)];
            u32 c = buf[(i + 67u) & (words - 1u)];
            u32 d = buf[(i + 255u) & (words - 1u)];
            acc += a ^ (b << 1) ^ (c >> 2) ^ (d * 3u);
            buf[i] = mix32(acc + a);
            if (acc & 0x10000u) {
                buf[(i + 3u) & (words - 1u)] ^= acc >> 9;
            }
        }
    }
    return acc;
}

__attribute__((noinline)) static u32 kern_combined(u32 *buf, u32 words, u32 rounds) {
    u32 acc = kern_mix(buf, words, rounds);
    acc ^= kern_state(buf, words, rounds >> 1);
    acc += kern_stride(buf, words, rounds >> 2);
    acc ^= kern_recursive(8, acc);
    return acc;
}

u32 bench_main(u32 which, u32 a, u32 b, u32 c) {
    switch (which) {
    case 0:
        return kern_div(a, b);
    case 1:
        return kern_copy((u32 *)a, (const u32 *)b, c);
    case 2:
        return kern_call(a, b);
    case 3:
        return kern_mix((u32 *)a, b, c);
    case 4:
        return kern_state((u32 *)a, b, c);
    case 5:
        return kern_recursive(a, b);
    case 6:
        return kern_stride((u32 *)a, b, c);
    case 7:
        return kern_combined((u32 *)a, b, c);
    default:
        return 0;
    }
}
