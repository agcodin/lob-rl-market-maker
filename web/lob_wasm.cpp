// WebAssembly binding over the engine headers, which are used as they are.
//
// One OrderBook lives in static memory per module instance. The exports are
// plain C functions so the page can call them without any Emscripten glue.
// Order ids are 64-bit in the engine but never exceed 2^51 (31 generation bits
// above 20 slot bits), so they cross the boundary exactly as doubles.
#include <emscripten/emscripten.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "lob/book.hpp"

#define EXPORT extern "C" EMSCRIPTEN_KEEPALIVE

using namespace lob;

namespace {

OrderBook book;

// SplitMix64. Fixed here so a seed means the same stream in every browser.
struct Rng {
    std::uint64_t state = 0;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    // Uniform on (0, 1], so log() and negative powers are always finite.
    double uniform() { return (static_cast<double>(next() >> 11) + 1.0) * 0x1.0p-53; }
    std::uint32_t below(std::uint32_t n) {
        return static_cast<std::uint32_t>(((next() >> 32) * n) >> 32);
    }
    int geometric(double mean) {
        return 1 + static_cast<int>(std::log(uniform()) / std::log(1.0 - 1.0 / mean));
    }
    double exponential(double rate) { return -std::log(uniform()) / rate; }
};

}  // namespace

// ---- engine --------------------------------------------------------------

EXPORT double lob_limit(int side, int price, int qty, int owner) {
    return static_cast<double>(book.limit(static_cast<Side>(side), price, qty, static_cast<OwnerId>(owner)));
}
EXPORT int lob_market(int side, int qty, int owner) {
    return book.market(static_cast<Side>(side), qty, static_cast<OwnerId>(owner));
}
EXPORT int lob_cancel(double id) { return book.cancel(static_cast<OrderId>(id)); }

EXPORT int lob_best_bid() { return book.best_bid(); }
EXPORT int lob_best_ask() { return book.best_ask(); }
EXPORT int lob_last_trade_price() { return book.last_trade_price(); }
EXPORT double lob_cum_volume() { return static_cast<double>(book.cum_volume()); }
EXPORT double lob_rejects() { return static_cast<double>(book.rejects()); }
EXPORT int lob_live_orders() { return book.live_orders(); }
EXPORT double lob_volume_at(int side, int price) {
    return static_cast<double>(book.volume_at(static_cast<Side>(side), price));
}
EXPORT int lob_count_at(int side, int price) { return book.count_at(static_cast<Side>(side), price); }
EXPORT int lob_qty_of(double id) { return book.qty_of(static_cast<OrderId>(id)); }
EXPORT double lob_queue_ahead(double id) {
    return static_cast<double>(book.queue_ahead(static_cast<OrderId>(id)));
}

// The event ring is read in place: `lob_events` is the address of slot 0 and
// `lob_events_total` counts every event since the last reset.
EXPORT const Event* lob_events() { return book.ring().data(); }
EXPORT double lob_events_total() { return static_cast<double>(book.ring().total()); }
EXPORT int lob_events_capacity() { return static_cast<int>(kRingSize); }

// ---- synthetic order flow ------------------------------------------------
//
// The same ingredients as python/lobrl/flow.py, rewritten as a continuous-time
// event simulation so that one step is exactly one order operation: Poisson
// limit orders at a geometric depth, cancellations whose rate rises near the
// touch, and Hawkes-clustered market orders with power-law sizes.
// It is a toy market. None of it is fitted to, or replayed from, real data.

namespace {

constexpr Tick   kStartMid     = 10000;
constexpr int    kSeedLevels   = 24;
constexpr double kLimitRate    = 20.0;
constexpr double kDepthMean    = 6.0;
constexpr int    kMaxDepth     = 40;
constexpr double kImprove      = 0.05;    // share of limits that better the touch
constexpr double kCancelRate   = 0.10;    // per resting order, at the touch
constexpr double kCancelDecay  = 0.7;
constexpr double kMarketRate   = 1.6;
constexpr double kExcite       = 0.6;
constexpr double kExciteDecay  = 1.6;
constexpr double kImbalance    = 0.35;
constexpr double kPull         = 0.0004;  // per tick; keeps the price near its start

struct FlowOrder {
    OrderId id;
    Tick    price;
    Side    side;
};

constexpr std::uint32_t kMaxFlowOrders = 1u << 15;
FlowOrder     flow_orders[kMaxFlowOrders];   // may hold dead ids until sampled
std::uint32_t flow_count = 0;
Rng           flow_rng;
double        flow_excitation = 0.0;
Tick          flow_ref = kStartMid;

void flow_drop(std::uint32_t k) { flow_orders[k] = flow_orders[--flow_count]; }

void flow_rest(Side side, Tick price, Qty qty) {
    const OrderId id = book.limit(side, price, qty, kNoise);
    if (id > 0) flow_orders[flow_count++] = {id, price, side};
}

int limit_size() { return 1 + static_cast<int>(flow_rng.exponential(1.0 / 20.0)); }

void flow_limit() {
    const Side side = (flow_rng.next() >> 63) ? kAsk : kBid;
    int depth = std::min(flow_rng.geometric(kDepthMean), kMaxDepth) - 1;
    if (flow_rng.uniform() < kImprove) depth = -1;
    Tick price;
    if (side == kBid) {
        price = (book.has_bid() ? book.best_bid() : flow_ref - 1) - depth;
        if (book.has_ask()) price = std::min(price, book.best_ask() - 1);
    } else {
        price = (book.has_ask() ? book.best_ask() : flow_ref + 1) + depth;
        if (book.has_bid()) price = std::max(price, book.best_bid() + 1);
    }
    flow_rest(side, std::clamp<Tick>(price, 1, static_cast<Tick>(kMaxTicks) - 1), limit_size());
}

void flow_market() {
    double bid = 0, ask = 0;
    for (int d = 0; d < 5; ++d) {
        if (book.has_bid()) bid += static_cast<double>(book.volume_at(kBid, book.best_bid() - d));
        if (book.has_ask()) ask += static_cast<double>(book.volume_at(kAsk, book.best_ask() + d));
    }
    const double imbalance = bid + ask > 0 ? (bid - ask) / (bid + ask) : 0.0;
    const double p_buy = std::clamp(0.5 + kImbalance * imbalance + kPull * (kStartMid - flow_ref), 0.05, 0.95);
    const Side side = flow_rng.uniform() < p_buy ? kBid : kAsk;
    const int size = static_cast<int>(std::min(10.0 * std::pow(flow_rng.uniform(), -1.0 / 1.5), 800.0));
    book.market(side, size, kNoise);
}

// Picks one flow order at random and cancels it with a probability that falls
// with its distance from the touch. Only ids created here are candidates, so
// the flow never cancels a visitor's order.
bool flow_cancel() {
    if (flow_count == 0) return false;
    const std::uint32_t k = flow_rng.below(flow_count);
    const FlowOrder o = flow_orders[k];
    if (!book.is_live(o.id)) {
        flow_drop(k);
        return false;
    }
    const Tick depth = 1 + (o.side == kBid ? book.best_bid() - o.price : o.price - book.best_ask());
    if (flow_rng.uniform() > std::pow(static_cast<double>(depth), -kCancelDecay)) return false;
    book.cancel(o.id);
    flow_drop(k);
    return true;
}

}  // namespace

EXPORT void flow_start(std::uint32_t seed) {
    book.reset();
    flow_rng.state = seed;
    flow_count = 0;
    flow_excitation = 0.0;
    flow_ref = kStartMid;
    for (int d = 1; d <= kSeedLevels; ++d) {
        for (int i = 0; i < 4; ++i) {
            flow_rest(kBid, kStartMid - d, limit_size());
            flow_rest(kAsk, kStartMid + d, limit_size());
        }
    }
}

// Runs exactly `operations` engine calls of synthetic flow.
EXPORT void flow_run(int operations) {
    while (operations > 0) {
        const double cancel_rate = kCancelRate * flow_count;
        // The excitation decays between arrivals, so its value now bounds the
        // rate until the next one; thinning below corrects for the decay.
        const double bound = kLimitRate + kMarketRate + flow_excitation + cancel_rate;
        const double before = flow_excitation;
        flow_excitation *= std::exp(-kExciteDecay * flow_rng.exponential(bound));

        double u = flow_rng.uniform() * bound;
        if ((u -= cancel_rate) <= 0 || flow_count == kMaxFlowOrders) {
            if (!flow_cancel()) continue;
        } else if ((u -= kLimitRate) <= 0) {
            flow_limit();
        } else if ((u -= before - flow_excitation) <= 0) {
            continue;
        } else {
            flow_market();
            flow_excitation += kExcite;
        }
        if (book.has_bid() && book.has_ask()) flow_ref = (book.best_bid() + book.best_ask()) / 2;
        --operations;
    }
}

// ---- benchmark -----------------------------------------------------------
//
// Browser clocks are too coarse to time one operation, or even a thousand. Each
// function below runs a whole batch in one call with no clock read inside, and
// keeps the book at a steady size, so the caller can make the batch as long as
// its clock requires. Random inputs are drawn in advance. Each returns the
// number of engine operations it performed.

namespace {

constexpr std::uint32_t kInputs  = 1u << 16;
constexpr std::uint32_t kWorking = 1u << 12;   // orders kept resting
constexpr int           kLevels  = 32;
constexpr int           kSnapshotDepth = 10;

struct Input {
    Tick          passive;     // never crosses
    Tick          price;       // crosses about one time in ten
    Side          side;
    bool          take;        // follow with a market order
    std::uint16_t victim;      // which resting order to cancel
};

Input         inputs[kInputs];
OrderId       working[kWorking];
std::uint32_t cursor = 0;
double        sink = 0;
Tick          snap_bid_px[kSnapshotDepth], snap_ask_px[kSnapshotDepth];
std::int64_t  snap_bid_vol[kSnapshotDepth], snap_ask_vol[kSnapshotDepth];

}  // namespace

EXPORT void bench_prepare() {
    book.reset();
    Rng rng{42};
    for (Input& in : inputs) {
        in.side = (rng.next() >> 63) ? kAsk : kBid;
        const int away = in.side == kBid ? -1 : 1;
        in.passive = kStartMid + away * (1 + static_cast<int>(rng.below(kLevels)));
        in.price = rng.below(10) == 0 ? kStartMid - away * (1 + static_cast<int>(rng.below(2))) : in.passive;
        in.take = rng.below(10) == 0;
        in.victim = static_cast<std::uint16_t>(rng.below(kWorking));
    }
    for (std::uint32_t i = 0; i < kWorking; ++i) {
        working[i] = book.limit(inputs[i].side, inputs[i].passive, 20, kNoise);
    }
    cursor = 0;
    sink = 0;
}

// Cancel a random resting order and rest a new one: two operations.
EXPORT double bench_add_cancel(int iterations) {
    for (int i = 0; i < iterations; ++i) {
        const Input& in = inputs[cursor++ & (kInputs - 1)];
        OrderId& slot = working[in.victim];
        book.cancel(slot);
        slot = book.limit(in.side, in.passive, 20, kNoise);
    }
    return 2.0 * iterations;
}

// Rest one order alone at a new best price and take it out: two operations.
EXPORT double bench_add_take(int iterations) {
    for (int i = 0; i < iterations; ++i) {
        const Side side = (i & 1) ? kBid : kAsk;
        book.limit(side, kStartMid, 30, kNoise);
        sink += book.market(side == kBid ? kAsk : kBid, 30, kNoise);
    }
    return 2.0 * iterations;
}

// Read the best ten levels of each side.
EXPORT double bench_snapshot(int iterations) {
    for (int i = 0; i < iterations; ++i) {
        book.snapshot(kSnapshotDepth, snap_bid_px, snap_bid_vol, snap_ask_px, snap_ask_vol);
        sink += static_cast<double>(snap_bid_vol[0] + snap_ask_vol[kSnapshotDepth - 1]);
    }
    return iterations;
}

// Limit orders, some of which cross, with market orders mixed in. Each limit
// replaces the one placed kWorking limits earlier. A cancel that finds its
// order already filled costs time but is not counted as an operation.
EXPORT double bench_mixed(int iterations) {
    double operations = 0;
    for (int i = 0; i < iterations; ++i) {
        const Input& in = inputs[cursor & (kInputs - 1)];
        OrderId& slot = working[cursor++ & (kWorking - 1)];
        operations += book.cancel(slot);
        slot = book.limit(in.side, in.price, 20, kNoise);
        operations += 1;
        if (in.take) {
            sink += book.market(in.side, 30, kNoise);
            operations += 1;
        }
    }
    return operations;
}

EXPORT double bench_sink() { return sink; }
