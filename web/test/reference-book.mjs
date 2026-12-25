// A second order book written from the rules alone: one plain array of resting
// orders in arrival order, scanned from the start every time. It shares no code
// and no data structure with the C++ engine.

const GRID = 1 << 17;

export class ReferenceBook {
  orders = [];        // { id, side, price, qty, owner }, oldest first
  events = [];
  seq = 0;
  nextId = 1;
  volume = 0;
  rejects = 0;
  lastTrade = -1;

  emit(type, side, id, price, qty, owner, aggressor) {
    this.events.push({ seq: this.seq++, type, side, id, price, qty, owner, aggressor });
  }

  best(side) {
    let best = -1;
    for (const o of this.orders) {
      if (o.side !== side) continue;
      if (best < 0 || (side === 0 ? o.price > best : o.price < best)) best = o.price;
    }
    return best;
  }

  match(side, qty, owner, acceptable) {
    while (qty > 0) {
      const price = this.best(1 - side);
      if (price < 0 || !acceptable(price)) break;
      const maker = this.orders.find((o) => o.side !== side && o.price === price);
      const traded = Math.min(qty, maker.qty);
      maker.qty -= traded;
      qty -= traded;
      this.volume += traded;
      this.lastTrade = price;
      this.emit(1, maker.side, maker.id, price, traded, maker.owner, owner);
      if (maker.qty === 0) this.orders.splice(this.orders.indexOf(maker), 1);
    }
    return qty;
  }

  // The new order's id, 0 if it filled completely, -1 if it was rejected.
  limit(side, price, qty, owner) {
    if (qty <= 0 || price < 0 || price >= GRID) {
      this.rejects++;
      this.emit(3, side, -1, price, qty, owner, owner);
      return -1;
    }
    const left = this.match(side, qty, owner, (p) => (side === 0 ? p <= price : p >= price));
    if (left === 0) return 0;
    const id = this.nextId++;
    this.orders.push({ id, side, price, qty: left, owner });
    this.emit(0, side, id, price, left, owner, owner);
    return id;
  }

  market(side, qty, owner) {
    return qty <= 0 ? 0 : qty - this.match(side, qty, owner, () => true);
  }

  cancel(id) {
    const at = this.orders.findIndex((o) => o.id === id);
    if (at < 0) return false;
    const [o] = this.orders.splice(at, 1);
    this.emit(2, o.side, id, o.price, o.qty, o.owner, o.owner);
    return true;
  }
}
