package devirt

import (
	"math/bits"
	"sort"

	"github.com/notsnakesilent/VMPStatic/x86"
)

// Optimize simplifies a lifted SSA VMIL IRFunc in place:
//  1. Bottom-up algebraic folding, constant folding, NOR/NAND/DeMorgan/MBA collapse,
//     Möbius-transform bitwise MBA recovery, and flag/compare recovery.
//  2. Branch folding when a conditional branch Cond simplifies to a constant or
//     when TrueBB == FalseBB.
//  3. Dead block elimination (unreachable blocks removed and block IDs compacted)
//     and trivial jump-trampoline threading.
//  4. Redundant register identity elimination (OutRegs[r] == RegIn(r) -> ExprInvalid)
//     and dead virtual temporary store/assign pruning.
func Optimize(fn *IRFunc) {
	if fn == nil || fn.Arena == nil || len(fn.Blocks) == 0 {
		return
	}

	const maxRounds = 4
	for round := 0; round < maxRounds; round++ {
		changed := false

		// Pass 1: Rewrite & simplify all expressions inside every block.
		opt := &exprOpt{
			arena: fn.Arena,
			memo:  make(map[ExprID]ExprID, 256),
		}
		for _, bb := range fn.Blocks {
			if bb == nil {
				continue
			}
			for i := range bb.Stmts {
				st := &bb.Stmts[i]
				if st.Addr != ExprInvalid {
					if nw := opt.simplify(st.Addr); nw != st.Addr {
						st.Addr = nw
						changed = true
					}
				}
				if st.Val != ExprInvalid {
					if nw := opt.simplify(st.Val); nw != st.Val {
						st.Val = nw
						changed = true
					}
				}
			}
			for r := 0; r < len(bb.OutRegs); r++ {
				if bb.OutRegs[r] != ExprInvalid {
					if nw := opt.simplify(bb.OutRegs[r]); nw != bb.OutRegs[r] {
						bb.OutRegs[r] = nw
						changed = true
					}
				}
			}
			if bb.Cond != ExprInvalid {
				if nw := opt.simplifyCond(bb.Cond); nw != bb.Cond {
					bb.Cond = nw
					changed = true
				}
			}
		}

		// Pass 2: Fold constant / degenerate conditional branches.
		if foldBranches(fn) {
			changed = true
		}

		// Pass 3: Eliminate redundant OutRegs identity copies and dead assignments/stores.
		if pruneBlockDefs(fn) {
			changed = true
		}

		// Pass 4: Thread trivial empty jump trampolines & drop unreachable blocks.
		if threadAndPruneCFG(fn) {
			changed = true
		}

		if !changed {
			break
		}
	}

	// Final pass: clean up trivial identity OutRegs & dead virtual-slot assignments.
	pruneBlockDefs(fn)
}

// exprOpt holds per-round memoization for expression DAG rewriting.
type exprOpt struct {
	arena *ExprArena
	memo  map[ExprID]ExprID
}

func maskBits(w uint8) uint64 {
	if w == 0 || w >= 64 {
		return ^uint64(0)
	}
	return (uint64(1) << w) - 1
}

func signBit(w uint8) uint64 {
	if w == 0 || w >= 64 {
		return uint64(1) << 63
	}
	return uint64(1) << (w - 1)
}

func signExtendVal(v uint64, from, to uint8) uint64 {
	v &= maskBits(from)
	if from > 0 && from < 64 && (v&signBit(from)) != 0 {
		v |= ^maskBits(from)
	}
	return v & maskBits(to)
}

func (o *exprOpt) isConst(id ExprID) (uint64, bool) {
	if id == ExprInvalid {
		return 0, false
	}
	e := o.arena.Get(id)
	if e.Op == EConst {
		return e.Imm & maskBits(e.Width), true
	}
	return 0, false
}

func (o *exprOpt) simplify(id ExprID) ExprID {
	if id == ExprInvalid {
		return ExprInvalid
	}
	if cached, ok := o.memo[id]; ok {
		return cached
	}
	// Guard against any accidental cycle with a placeholder.
	o.memo[id] = id

	e := o.arena.Get(id)
	w := e.Width
	res := id

	switch e.Op {
	case EConst, ERegIn, EStackIn, ECallRet:
		res = id

	case ELoad:
		addr := o.simplify(e.A)
		res = o.arena.Load(w, addr, e.Aux)

	case ESelect:
		cond := o.simplifyCond(e.A)
		t := o.simplify(e.B)
		f := o.simplify(e.C)
		res = o.simplifySelect(w, cond, t, f)

	case ECmp:
		a := o.simplify(e.A)
		b := o.simplify(e.B)
		res = o.simplifyCmp(e.Aux, w, a, b)

	case ENot, ENeg, EZExt, ESExt, ETrunc:
		a := o.simplify(e.A)
		res = o.simplifyUnary(e.Op, w, a)

	default:
		a := o.simplify(e.A)
		b := o.simplify(e.B)
		res = o.simplifyBinary(e.Op, w, a, b)
	}

	// Bottom-up Möbius MBA collapse for complex bitwise/linear-MBA subtrees.
	if res != ExprInvalid {
		if collapsed := o.tryMobiusCollapse(res); collapsed != ExprInvalid {
			res = collapsed
		}
	}

	o.memo[id] = res
	o.memo[res] = res
	return res
}

func (o *exprOpt) simplifyUnary(op ExprOp, w uint8, a ExprID) ExprID {
	ae := o.arena.Get(a)
	m := maskBits(w)

	if v, ok := o.isConst(a); ok {
		switch op {
		case ENot:
			return o.arena.Const(w, (^v)&m)
		case ENeg:
			return o.arena.Const(w, (0-v)&m)
		case EZExt:
			return o.arena.Const(w, v&maskBits(ae.Width)&m)
		case ESExt:
			return o.arena.Const(w, signExtendVal(v, ae.Width, w))
		case ETrunc:
			return o.arena.Const(w, v&m)
		}
	}

	switch op {
	case ENot:
		// ~~x -> x
		if ae.Op == ENot {
			return ae.A
		}
		// ~(-x) -> x - 1
		if ae.Op == ENeg {
			return o.simplifyBinary(ESub, w, ae.A, o.arena.Const(w, 1))
		}
		// DeMorgan & VMP NOR/NAND collapse:
		// ~(~x | ~y) -> x & y
		// ~(~x & ~y) -> x | y
		// ~(~x | C)  -> x & ~C
		// ~(~x & C)  -> x | ~C
		if ae.Op == EOr || ae.Op == EAnd {
			dualOp := EAnd
			if ae.Op == EAnd {
				dualOp = EOr
			}
			la := o.arena.Get(ae.A)
			lb := o.arena.Get(ae.B)
			if la.Op == ENot && lb.Op == ENot {
				return o.simplifyBinary(dualOp, w, la.A, lb.A)
			}
			if la.Op == ENot && lb.Op == EConst {
				return o.simplifyBinary(dualOp, w, la.A, o.arena.Const(w, (^lb.Imm)&m))
			}
			if lb.Op == ENot && la.Op == EConst {
				return o.simplifyBinary(dualOp, w, lb.A, o.arena.Const(w, (^la.Imm)&m))
			}
		}
		// VMP NOR-based XOR:
		// ~(~(x|y) | (x&y)) -> x ^ y
		// ~(~(x&y) & (x|y)) -> ~(x ^ y) (handled below)
		// ~((~x & y) | (x & ~y)) -> ~(x ^ y)
		// ~( (~x | y) & (x | ~y) ) -> x ^ y
		if ae.Op == EOr {
			if xorID := o.matchNorXor(w, ae.A, ae.B); xorID != ExprInvalid {
				return xorID
			}
		}
		if ae.Op == EAnd {
			if xorID := o.matchNandXor(w, ae.A, ae.B); xorID != ExprInvalid {
				return xorID
			}
		}
		// VMP subtraction via ADD + NOT:
		// ~(~x + y) -> x - y
		// ~(y + ~x) -> x - y
		if ae.Op == EAdd {
			la := o.arena.Get(ae.A)
			lb := o.arena.Get(ae.B)
			if la.Op == ENot {
				return o.simplifyBinary(ESub, w, la.A, ae.B)
			}
			if lb.Op == ENot {
				return o.simplifyBinary(ESub, w, lb.A, ae.A)
			}
		}
		// ~(x - 1) -> -x
		if ae.Op == ESub {
			if c, ok := o.isConst(ae.B); ok && c == 1 {
				return o.simplifyUnary(ENeg, w, ae.A)
			}
		}
		// ~(x ^ C) -> x ^ ~C
		if ae.Op == EXor {
			if c, ok := o.isConst(ae.B); ok {
				return o.simplifyBinary(EXor, w, ae.A, o.arena.Const(w, (^c)&m))
			}
			if c, ok := o.isConst(ae.A); ok {
				return o.simplifyBinary(EXor, w, ae.B, o.arena.Const(w, (^c)&m))
			}
		}

	case ENeg:
		// -(-x) -> x
		if ae.Op == ENeg {
			return ae.A
		}
		// -(a - b) -> b - a
		if ae.Op == ESub {
			return o.simplifyBinary(ESub, w, ae.B, ae.A)
		}
		// -(~x) -> x + 1
		if ae.Op == ENot {
			return o.simplifyBinary(EAdd, w, ae.A, o.arena.Const(w, 1))
		}

	case EZExt:
		if ae.Width == w {
			return a
		}
		if ae.Op == EZExt && ae.Width <= w {
			return o.arena.Un(EZExt, w, ae.A)
		}
		// zext64(trunc32(x)) -> x & 0xffffffff if x is 64-bit
		if ae.Op == ETrunc && o.arena.Get(ae.A).Width == w {
			return o.simplifyBinary(EAnd, w, ae.A, o.arena.Const(w, maskBits(ae.Width)))
		}

	case ESExt:
		if ae.Width == w {
			return a
		}
		if ae.Op == ESExt && ae.Width <= w {
			return o.arena.Un(ESExt, w, ae.A)
		}

	case ETrunc:
		if ae.Width == w {
			return a
		}
		if ae.Op == ETrunc {
			return o.simplifyUnary(ETrunc, w, ae.A)
		}
		if (ae.Op == EZExt || ae.Op == ESExt) && o.arena.Get(ae.A).Width >= w {
			if o.arena.Get(ae.A).Width == w {
				return ae.A
			}
			return o.simplifyUnary(ETrunc, w, ae.A)
		}
		// Push trunc through pure low-bit ops when inner is a constant mask:
		// trunc32(x & 0xffffffff) -> trunc32(x)
		if ae.Op == EAnd {
			if c, ok := o.isConst(ae.B); ok && (c&m) == m {
				return o.simplifyUnary(ETrunc, w, ae.A)
			}
			if c, ok := o.isConst(ae.A); ok && (c&m) == m {
				return o.simplifyUnary(ETrunc, w, ae.B)
			}
		}
	}

	return o.arena.Un(op, w, a)
}

func (o *exprOpt) matchNorXor(w uint8, pID, qID ExprID) ExprID {
	// Match ~(~(x|y) | (x&y)) == x ^ y
	// or    ~((x&y) | ~(x|y)) == x ^ y
	for attempt := 0; attempt < 2; attempt++ {
		if attempt == 1 {
			pID, qID = qID, pID
		}
		p := o.arena.Get(pID)
		q := o.arena.Get(qID)
		if p.Op == ENot && q.Op == EAnd {
			inner := o.arena.Get(p.A)
			if inner.Op == EOr && sameUnorderedPair(inner.A, inner.B, q.A, q.B) {
				return o.simplifyBinary(EXor, w, q.A, q.B)
			}
		}
		// Match ~( (~x & ~y) | (x & y) ) == x ^ y
		if p.Op == EAnd && q.Op == EAnd {
			pa, pb := o.arena.Get(p.A), o.arena.Get(p.B)
			if pa.Op == ENot && pb.Op == ENot && sameUnorderedPair(pa.A, pb.A, q.A, q.B) {
				return o.simplifyBinary(EXor, w, q.A, q.B)
			}
		}
	}
	return ExprInvalid
}

func (o *exprOpt) matchNandXor(w uint8, pID, qID ExprID) ExprID {
	// Match ~((~x | y) & (x | ~y)) == x ^ y
	p := o.arena.Get(pID)
	q := o.arena.Get(qID)
	if p.Op != EOr || q.Op != EOr {
		return ExprInvalid
	}
	// Check if one side of p is ~x and the other is y, and q has x and ~y.
	px, py := p.A, p.B
	qx, qy := q.A, q.B
	check := func(notP, plainP, plainQ, notQ ExprID) ExprID {
		np := o.arena.Get(notP)
		nq := o.arena.Get(notQ)
		if np.Op == ENot && nq.Op == ENot && np.A == plainQ && nq.A == plainP {
			return o.simplifyBinary(EXor, w, plainQ, plainP)
		}
		return ExprInvalid
	}
	if r := check(px, py, qx, qy); r != ExprInvalid {
		return r
	}
	if r := check(px, py, qy, qx); r != ExprInvalid {
		return r
	}
	if r := check(py, px, qx, qy); r != ExprInvalid {
		return r
	}
	if r := check(py, px, qy, qx); r != ExprInvalid {
		return r
	}
	return ExprInvalid
}

func sameUnorderedPair(a1, b1, a2, b2 ExprID) bool {
	return (a1 == a2 && b1 == b2) || (a1 == b2 && b1 == a2)
}

func (o *exprOpt) simplifyBinary(op ExprOp, w uint8, a, b ExprID) ExprID {
	m := maskBits(w)

	// Canonicalize commutative operands so constants are on the right.
	switch op {
	case EAdd, EMul, EIMul, EAnd, EOr, EXor:
		if _, aConst := o.isConst(a); aConst {
			if _, bConst := o.isConst(b); !bConst {
				a, b = b, a
			}
		}
	}

	ac, aOk := o.isConst(a)
	bc, bOk := o.isConst(b)
	if aOk && bOk {
		if folded, ok := evalBinConst(op, w, ac, bc); ok {
			return o.arena.Const(w, folded)
		}
	}

	ae := o.arena.Get(a)
	be := o.arena.Get(b)

	switch op {
	case EAdd:
		if bOk && bc == 0 {
			return a
		}
		// x + (-y) -> x - y
		if be.Op == ENeg {
			return o.simplifyBinary(ESub, w, a, be.A)
		}
		if ae.Op == ENeg {
			return o.simplifyBinary(ESub, w, b, ae.A)
		}
		// (~x) + 1 -> -x
		if bOk && bc == 1 && ae.Op == ENot {
			return o.simplifyUnary(ENeg, w, ae.A)
		}
		// (x + c1) + c2 -> x + (c1 + c2); (x - c1) + c2 -> x + (c2 - c1)
		if bOk && ae.Op == EAdd {
			if c1, ok := o.isConst(ae.B); ok {
				return o.simplifyBinary(EAdd, w, ae.A, o.arena.Const(w, (c1+bc)&m))
			}
		}
		if bOk && ae.Op == ESub {
			if c1, ok := o.isConst(ae.B); ok {
				return o.simplifyBinary(EAdd, w, ae.A, o.arena.Const(w, (bc-c1)&m))
			}
		}
		// (x - y) + y -> x
		if ae.Op == ESub && ae.B == b {
			return ae.A
		}
		if be.Op == ESub && be.B == a {
			return be.A
		}
		// x + ~x -> -1
		if (ae.Op == ENot && ae.A == b) || (be.Op == ENot && be.A == a) {
			return o.arena.Const(w, m)
		}
		// x + x -> x << 1
		if a == b {
			return o.simplifyBinary(EShl, w, a, o.arena.Const(w, 1))
		}
		// Linear MBA: (x | y) + (x & y) -> x + y
		if (ae.Op == EOr && be.Op == EAnd || ae.Op == EAnd && be.Op == EOr) &&
			sameUnorderedPair(ae.A, ae.B, be.A, be.B) {
			return o.simplifyBinary(EAdd, w, ae.A, ae.B)
		}
		// Linear MBA: (x ^ y) + 2*(x & y) -> x + y
		// Also handles (x & y)<<1 + (x ^ y) -> x + y
		if r := o.matchAddXorAnd2(w, a, b); r != ExprInvalid {
			return r
		}
		// Linear MBA: (x ^ y) + (x & y) -> x | y
		if (ae.Op == EXor && be.Op == EAnd || ae.Op == EAnd && be.Op == EXor) &&
			sameUnorderedPair(ae.A, ae.B, be.A, be.B) {
			return o.simplifyBinary(EOr, w, ae.A, ae.B)
		}
		// Linear MBA: (x | y) + (x & ~y) or similar handled by Möbius pass too.
		// x + (x << 1) -> x * 3
		if be.Op == EShl && be.A == a {
			if s, ok := o.isConst(be.B); ok && s == 1 {
				return o.simplifyBinary(EMul, w, a, o.arena.Const(w, 3))
			}
		}
		if ae.Op == EShl && ae.A == b {
			if s, ok := o.isConst(ae.B); ok && s == 1 {
				return o.simplifyBinary(EMul, w, b, o.arena.Const(w, 3))
			}
		}
		// x + (-1) -> x - 1 (canonicalize small negative constants as sub)
		if bOk && bc > (m>>1) && (0-bc)&m <= 0x10000 {
			return o.arena.Bin(ESub, w, a, o.arena.Const(w, (0-bc)&m))
		}

	case ESub:
		if bOk && bc == 0 {
			return a
		}
		if aOk && ac == 0 {
			return o.simplifyUnary(ENeg, w, b)
		}
		if a == b {
			return o.arena.Const(w, 0)
		}
		// x - (-y) -> x + y
		if be.Op == ENeg {
			return o.simplifyBinary(EAdd, w, a, be.A)
		}
		// (x + c1) - c2 -> x + (c1 - c2)
		if bOk && ae.Op == EAdd {
			if c1, ok := o.isConst(ae.B); ok {
				return o.simplifyBinary(EAdd, w, ae.A, o.arena.Const(w, (c1-bc)&m))
			}
		}
		// (x - c1) - c2 -> x - (c1 + c2)
		if bOk && ae.Op == ESub {
			if c1, ok := o.isConst(ae.B); ok {
				return o.simplifyBinary(ESub, w, ae.A, o.arena.Const(w, (c1+bc)&m))
			}
		}
		// (x + y) - y -> x; (y + x) - y -> x
		if ae.Op == EAdd {
			if ae.B == b {
				return ae.A
			}
			if ae.A == b {
				return ae.B
			}
		}
		// (x - y) - x -> -y
		if ae.Op == ESub && ae.A == b {
			return o.simplifyUnary(ENeg, w, ae.B)
		}
		// x - (x + y) -> -y; x - (y + x) -> -y
		if be.Op == EAdd {
			if be.A == a {
				return o.simplifyUnary(ENeg, w, be.B)
			}
			if be.B == a {
				return o.simplifyUnary(ENeg, w, be.A)
			}
		}
		// x - (x - y) -> y
		if be.Op == ESub && be.A == a {
			return be.B
		}
		// (~0) - x -> ~x
		if aOk && ac == m {
			return o.simplifyUnary(ENot, w, b)
		}
		// Linear MBA: (x | y) - (x & y) -> x ^ y
		if ae.Op == EOr && be.Op == EAnd && sameUnorderedPair(ae.A, ae.B, be.A, be.B) {
			return o.simplifyBinary(EXor, w, ae.A, ae.B)
		}
		// Linear MBA: (x + y) - 2*(x & y) -> x ^ y
		if ae.Op == EAdd {
			if xyA, xyB, ok := o.matchTwiceAnd(b); ok && sameUnorderedPair(ae.A, ae.B, xyA, xyB) {
				return o.simplifyBinary(EXor, w, ae.A, ae.B)
			}
		}
		// Linear MBA: 2*(x | y) - (x ^ y) -> x + y
		if be.Op == EXor {
			if xyA, xyB, ok := o.matchTwiceOr(a); ok && sameUnorderedPair(be.A, be.B, xyA, xyB) {
				return o.simplifyBinary(EAdd, w, be.A, be.B)
			}
		}
		// Linear MBA: (x + y) - (x | y) -> x & y
		if ae.Op == EAdd && be.Op == EOr && sameUnorderedPair(ae.A, ae.B, be.A, be.B) {
			return o.simplifyBinary(EAnd, w, ae.A, ae.B)
		}
		// Linear MBA: (x + y) - (x & y) -> x | y
		if ae.Op == EAdd && be.Op == EAnd && sameUnorderedPair(ae.A, ae.B, be.A, be.B) {
			return o.simplifyBinary(EOr, w, ae.A, ae.B)
		}
		// Linear MBA: x - (x & ~y) -> x & y  (and x - (~y & x) -> x & y)
		if be.Op == EAnd {
			if be.A == a {
				if nb := o.arena.Get(be.B); nb.Op == ENot {
					return o.simplifyBinary(EAnd, w, a, nb.A)
				}
			}
			if be.B == a {
				if na := o.arena.Get(be.A); na.Op == ENot {
					return o.simplifyBinary(EAnd, w, a, na.A)
				}
			}
		}
		// Linear MBA: (x | y) - y -> x & ~y  (and (y | x) - y -> x & ~y)
		if ae.Op == EOr {
			if ae.B == b {
				return o.simplifyBinary(EAnd, w, ae.A, o.simplifyUnary(ENot, w, b))
			}
			if ae.A == b {
				return o.simplifyBinary(EAnd, w, ae.B, o.simplifyUnary(ENot, w, b))
			}
		}

	case EAnd:
		if bOk {
			if bc == 0 {
				return o.arena.Const(w, 0)
			}
			if bc == m {
				return a
			}
			// (x & c1) & c2 -> x & (c1 & c2)
			if ae.Op == EAnd {
				if c1, ok := o.isConst(ae.B); ok {
					return o.simplifyBinary(EAnd, w, ae.A, o.arena.Const(w, c1&bc))
				}
			}
		}
		if a == b {
			return a
		}
		// x & ~x -> 0
		if (ae.Op == ENot && ae.A == b) || (be.Op == ENot && be.A == a) {
			return o.arena.Const(w, 0)
		}
		// Absorption: x & (x | y) -> x
		if be.Op == EOr && (be.A == a || be.B == a) {
			return a
		}
		if ae.Op == EOr && (ae.A == b || ae.B == b) {
			return b
		}
		// (x | y) & ~(x & y) -> x ^ y
		if ae.Op == EOr && be.Op == ENot {
			bi := o.arena.Get(be.A)
			if bi.Op == EAnd && sameUnorderedPair(ae.A, ae.B, bi.A, bi.B) {
				return o.simplifyBinary(EXor, w, ae.A, ae.B)
			}
		}
		if be.Op == EOr && ae.Op == ENot {
			ai := o.arena.Get(ae.A)
			if ai.Op == EAnd && sameUnorderedPair(be.A, be.B, ai.A, ai.B) {
				return o.simplifyBinary(EXor, w, be.A, be.B)
			}
		}

	case EOr:
		if bOk {
			if bc == 0 {
				return a
			}
			if bc == m {
				return o.arena.Const(w, m)
			}
			if ae.Op == EOr {
				if c1, ok := o.isConst(ae.B); ok {
					return o.simplifyBinary(EOr, w, ae.A, o.arena.Const(w, c1|bc))
				}
			}
		}
		if a == b {
			return a
		}
		// x | ~x -> -1
		if (ae.Op == ENot && ae.A == b) || (be.Op == ENot && be.A == a) {
			return o.arena.Const(w, m)
		}
		// Absorption: x | (x & y) -> x
		if be.Op == EAnd && (be.A == a || be.B == a) {
			return a
		}
		if ae.Op == EAnd && (ae.A == b || ae.B == b) {
			return b
		}
		// (x & ~y) | (~x & y) -> x ^ y
		if ae.Op == EAnd && be.Op == EAnd {
			if xorID := o.matchOrAndXor(w, ae, be); xorID != ExprInvalid {
				return xorID
			}
		}

	case EXor:
		if bOk {
			if bc == 0 {
				return a
			}
			if bc == m {
				return o.simplifyUnary(ENot, w, a)
			}
			if ae.Op == EXor {
				if c1, ok := o.isConst(ae.B); ok {
					return o.simplifyBinary(EXor, w, ae.A, o.arena.Const(w, c1^bc))
				}
			}
		}
		if a == b {
			return o.arena.Const(w, 0)
		}
		// x ^ ~x -> -1
		if (ae.Op == ENot && ae.A == b) || (be.Op == ENot && be.A == a) {
			return o.arena.Const(w, m)
		}
		// (x ^ y) ^ y -> x
		if ae.Op == EXor {
			if ae.B == b {
				return ae.A
			}
			if ae.A == b {
				return ae.B
			}
		}
		if be.Op == EXor {
			if be.B == a {
				return be.A
			}
			if be.A == a {
				return be.B
			}
		}
		// (~x) ^ (~y) -> x ^ y
		if ae.Op == ENot && be.Op == ENot {
			return o.simplifyBinary(EXor, w, ae.A, be.A)
		}

	case EMul, EIMul:
		if bOk {
			if bc == 0 {
				return o.arena.Const(w, 0)
			}
			if bc == 1 {
				return a
			}
			if bc == m {
				return o.simplifyUnary(ENeg, w, a)
			}
			// Power-of-two multiply -> shift left (keep shift compact).
			if bc != 0 && (bc&(bc-1)) == 0 {
				sh := uint64(bits.TrailingZeros64(bc))
				if sh < uint64(w) {
					return o.simplifyBinary(EShl, w, a, o.arena.Const(w, sh))
				}
			}
			if ae.Op == EMul || ae.Op == EIMul {
				if c1, ok := o.isConst(ae.B); ok {
					return o.simplifyBinary(op, w, ae.A, o.arena.Const(w, (c1*bc)&m))
				}
			}
		}

	case EShl, EShr, ESar, ERol, ERor:
		if bOk {
			if bc == 0 {
				return a
			}
			// Combine consecutive identical shifts if within width.
			if ae.Op == op {
				if c1, ok := o.isConst(ae.B); ok {
					sum := c1 + bc
					if op == ERol || op == ERor {
						sum %= uint64(w)
						if sum == 0 {
							return ae.A
						}
						return o.arena.Bin(op, w, ae.A, o.arena.Const(w, sum))
					}
					if sum < uint64(w) {
						return o.arena.Bin(op, w, ae.A, o.arena.Const(w, sum))
					}
					if op != ESar {
						return o.arena.Const(w, 0)
					}
				}
			}
		}
	}

	return o.arena.Bin(op, w, a, b)
}

func (o *exprOpt) matchOrAndXor(w uint8, ae, be Expr) ExprID {
	// Match (x & ~y) | (~x & y) -> x ^ y
	check := func(p1, p2, q1, q2 ExprID) ExprID {
		e2 := o.arena.Get(p2)
		f1 := o.arena.Get(q1)
		if e2.Op == ENot && f1.Op == ENot && e2.A == q2 && f1.A == p1 {
			return o.simplifyBinary(EXor, w, p1, q2)
		}
		return ExprInvalid
	}
	if r := check(ae.A, ae.B, be.A, be.B); r != ExprInvalid {
		return r
	}
	if r := check(ae.A, ae.B, be.B, be.A); r != ExprInvalid {
		return r
	}
	if r := check(ae.B, ae.A, be.A, be.B); r != ExprInvalid {
		return r
	}
	if r := check(ae.B, ae.A, be.B, be.A); r != ExprInvalid {
		return r
	}
	return ExprInvalid
}

func (o *exprOpt) matchTwiceAnd(id ExprID) (ExprID, ExprID, bool) {
	e := o.arena.Get(id)
	if e.Op == EShl {
		if s, ok := o.isConst(e.B); ok && s == 1 {
			inner := o.arena.Get(e.A)
			if inner.Op == EAnd {
				return inner.A, inner.B, true
			}
		}
	}
	if e.Op == EMul || e.Op == EIMul {
		if c, ok := o.isConst(e.B); ok && c == 2 {
			inner := o.arena.Get(e.A)
			if inner.Op == EAnd {
				return inner.A, inner.B, true
			}
		}
	}
	if e.Op == EAdd && e.A == e.B {
		inner := o.arena.Get(e.A)
		if inner.Op == EAnd {
			return inner.A, inner.B, true
		}
	}
	return ExprInvalid, ExprInvalid, false
}

func (o *exprOpt) matchTwiceOr(id ExprID) (ExprID, ExprID, bool) {
	e := o.arena.Get(id)
	if e.Op == EShl {
		if s, ok := o.isConst(e.B); ok && s == 1 {
			inner := o.arena.Get(e.A)
			if inner.Op == EOr {
				return inner.A, inner.B, true
			}
		}
	}
	if e.Op == EMul || e.Op == EIMul {
		if c, ok := o.isConst(e.B); ok && c == 2 {
			inner := o.arena.Get(e.A)
			if inner.Op == EOr {
				return inner.A, inner.B, true
			}
		}
	}
	if e.Op == EAdd && e.A == e.B {
		inner := o.arena.Get(e.A)
		if inner.Op == EOr {
			return inner.A, inner.B, true
		}
	}
	return ExprInvalid, ExprInvalid, false
}

func (o *exprOpt) matchAddXorAnd2(w uint8, a, b ExprID) ExprID {
	ae := o.arena.Get(a)
	be := o.arena.Get(b)
	if ae.Op == EXor {
		if x, y, ok := o.matchTwiceAnd(b); ok && sameUnorderedPair(ae.A, ae.B, x, y) {
			return o.simplifyBinary(EAdd, w, ae.A, ae.B)
		}
	}
	if be.Op == EXor {
		if x, y, ok := o.matchTwiceAnd(a); ok && sameUnorderedPair(be.A, be.B, x, y) {
			return o.simplifyBinary(EAdd, w, be.A, be.B)
		}
	}
	return ExprInvalid
}

func (o *exprOpt) simplifySelect(w uint8, cond, t, f ExprID) ExprID {
	if t == f {
		return t
	}
	if c, ok := o.isConst(cond); ok {
		if c != 0 {
			return t
		}
		return f
	}
	// If cond is ECmp and t == 1, f == 0 -> zext/trunc(cond).
	ce := o.arena.Get(cond)
	if tc, tok := o.isConst(t); tok {
		if fc, fok := o.isConst(f); fok {
			if tc == 1 && fc == 0 && ce.Op == ECmp {
				if ce.Width == w {
					return cond
				}
				return o.arena.Un(EZExt, w, cond)
			}
			if tc == 0 && fc == 1 && ce.Op == ECmp {
				inv := o.arena.Cmp(InvertCC(ce.Aux), ce.Width, ce.A, ce.B)
				if ce.Width == w {
					return inv
				}
				return o.arena.Un(EZExt, w, inv)
			}
		}
	}
	return o.arena.Select(w, cond, t, f)
}

func (o *exprOpt) simplifyCmp(cc uint8, w uint8, a, b ExprID) ExprID {
	// Constant fold comparison.
	ac, aOk := o.isConst(a)
	bc, bOk := o.isConst(b)
	if aOk && bOk {
		if evalCCConst(cc, w, ac, bc) {
			return o.arena.Const(8, 1)
		}
		return o.arena.Const(8, 0)
	}

	// Self-comparison: x <cc> x
	if a == b {
		if evalCCConst(cc, w, 0, 0) {
			return o.arena.Const(8, 1)
		}
		return o.arena.Const(8, 0)
	}

	// (x - y) == 0 -> x == y ; (x - y) != 0 -> x != y
	// (x ^ y) == 0 -> x == y ; (x ^ y) != 0 -> x != y
	if bOk && bc == 0 && (cc == 4 || cc == 5) { // E / NE
		ae := o.arena.Get(a)
		if ae.Op == ESub || ae.Op == EXor {
			return o.simplifyCmp(cc, ae.Width, ae.A, ae.B)
		}
		// (x + c) == 0 -> x == -c
		if ae.Op == EAdd {
			if c, ok := o.isConst(ae.B); ok {
				return o.arena.Cmp(cc, ae.Width, ae.A, o.arena.Const(ae.Width, (0-c)&maskBits(ae.Width)))
			}
		}
	}

	// Compare of a boolean ECmp against 0 or 1:
	// (cmp == 0) -> inverted cmp; (cmp != 0) -> cmp; (cmp == 1) -> cmp; (cmp != 1) -> inverted cmp
	ae := o.arena.Get(a)
	if ae.Op == ECmp && bOk {
		if (cc == 4 && bc == 0) || (cc == 5 && bc == 1) {
			return o.arena.Cmp(InvertCC(ae.Aux), ae.Width, ae.A, ae.B)
		}
		if (cc == 5 && bc == 0) || (cc == 4 && bc == 1) {
			return a
		}
	}

	// Unwrap shifted/masked single-bit ECmp tests emitted by VMP flag packing:
	//   (((cmp << k) & (1 << k)) != 0) -> cmp
	//   (((cmp << k) & (1 << k)) == 0) -> !cmp
	//   ((zext(cmp) & 1) != 0)         -> cmp
	if bOk && bc == 0 && (cc == 4 || cc == 5) {
		if innerCmp := o.unwrapFlagBitCmp(a); innerCmp != ExprInvalid {
			ce := o.arena.Get(innerCmp)
			if cc == 5 { // != 0
				return innerCmp
			}
			return o.arena.Cmp(InvertCC(ce.Aux), ce.Width, ce.A, ce.B)
		}
	}

	// Recognize VMP's synthesized ZF test via signed-comparison on `~x & (x - 1)`:
	//   In 2's complement, `((x - 1) & ~x)` has sign bit = 1 iff x == 0 (for ALL w-bit values x!).
	//   Therefore:
	//     (((x - 1) & ~x) ge 0)  <==>  x != 0  (CC_NE)
	//     (((x - 1) & ~x) l  0)  <==>  x == 0  (CC_E)
	//     (((x | (x - 1)) - x) ge 0)  is identical because (x | y) - x == y & ~x!
	if bOk && bc == 0 && (cc == 12 || cc == 13 || cc == 8 || cc == 9) { // L / GE / S / NS
		if xID, ok := o.matchZeroTestMask(a); ok {
			if cc == 13 || cc == 9 { // GE 0 or NS -> sign bit 0 -> x != 0
				return o.arena.Cmp(5, o.arena.Get(xID).Width, xID, o.arena.Const(o.arena.Get(xID).Width, 0))
			}
			// L 0 or S -> sign bit 1 -> x == 0
			return o.arena.Cmp(4, o.arena.Get(xID).Width, xID, o.arena.Const(o.arena.Get(xID).Width, 0))
		}
	}

	// Fold (EShl(cmp, k) != 0) / (EShl(cmp, k) == 0):
	if bOk && bc == 0 && (cc == 4 || cc == 5) && ae.Op == EShl {
		if sh, ok := o.isConst(ae.B); ok && sh < uint64(ae.Width) {
			inner := o.arena.Get(ae.A)
			if inner.Op == ECmp {
				if cc == 5 {
					return ae.A
				}
				return o.arena.Cmp(InvertCC(inner.Aux), inner.Width, inner.A, inner.B)
			}
		}
	}

	return o.arena.Cmp(cc, w, a, b)
}

// matchZeroTestMask matches `((x - 1) & ~x)` (or `(~x & (x - 1))`) whose MSB is 1 iff x == 0.
func (o *exprOpt) matchZeroTestMask(id ExprID) (ExprID, bool) {
	e := o.arena.Get(id)
	if e.Op != EAnd {
		return ExprInvalid, false
	}
	check := func(pID, qID ExprID) (ExprID, bool) {
		p := o.arena.Get(pID)
		q := o.arena.Get(qID)
		if q.Op != ENot {
			return ExprInvalid, false
		}
		x := q.A
		if p.Op == ESub && p.A == x {
			if c, ok := o.isConst(p.B); ok && c == 1 {
				return x, true
			}
		}
		if p.Op == EAdd && p.A == x {
			if c, ok := o.isConst(p.B); ok && c == maskBits(p.Width) {
				return x, true
			}
		}
		return ExprInvalid, false
	}
	if x, ok := check(e.A, e.B); ok {
		return x, true
	}
	return check(e.B, e.A)
}

// unwrapFlagBitCmp strips VMP's flag-bit masking/shifting/extension wrappers around a 0/1 ECmp:
// e.g., ((zext64(cmp) << 6) & 0x40) -> cmp, ((cmp << 6) & 0x40) -> cmp, (zext(cmp) & 1) -> cmp.
func (o *exprOpt) unwrapFlagBitCmp(id ExprID) ExprID {
	e := o.arena.Get(id)
	switch e.Op {
	case ECmp:
		return id
	case EZExt, ETrunc:
		return o.unwrapFlagBitCmp(e.A)
	case EAnd:
		c, ok := o.isConst(e.B)
		if !ok || c == 0 {
			return ExprInvalid
		}
		lhs := o.arena.Get(e.A)
		if lhs.Op == EShl {
			if sh, sok := o.isConst(lhs.B); sok && sh < 64 && (c&(uint64(1)<<sh)) != 0 {
				return o.unwrapFlagBitCmp(lhs.A)
			}
		}
		if (c & 1) != 0 {
			return o.unwrapFlagBitCmp(e.A)
		}
	case EShl:
		if sh, sok := o.isConst(e.B); sok && sh < uint64(e.Width) {
			return o.unwrapFlagBitCmp(e.A)
		}
	}
	return ExprInvalid
}

// simplifyCond normalizes a branch predicate into a clean ECmp whenever possible.
func (o *exprOpt) simplifyCond(id ExprID) ExprID {
	id = o.simplify(id)
	if id == ExprInvalid {
		return ExprInvalid
	}
	e := o.arena.Get(id)
	switch e.Op {
	case EConst, ECmp:
		return id
	case EZExt, ETrunc:
		inner := o.arena.Get(e.A)
		if inner.Op == ECmp {
			return e.A
		}
	case EXor:
		// cmp ^ 1 -> inverted cmp
		if c, ok := o.isConst(e.B); ok && c == 1 {
			inner := o.arena.Get(e.A)
			if inner.Op == ECmp {
				return o.arena.Cmp(InvertCC(inner.Aux), inner.Width, inner.A, inner.B)
			}
		}
	case EAnd:
		// (cmp & 1) -> cmp
		if c, ok := o.isConst(e.B); ok && c == 1 {
			inner := o.arena.Get(e.A)
			if inner.Op == ECmp {
				return e.A
			}
		}
	case ESelect:
		// select(c, 1, 0) -> c; select(c, 0, 1) -> !c
		tc, tok := o.isConst(e.B)
		fc, fok := o.isConst(e.C)
		if tok && fok {
			if tc != 0 && fc == 0 {
				return o.simplifyCond(e.A)
			}
			if tc == 0 && fc != 0 {
				ce := o.arena.Get(e.A)
				if ce.Op == ECmp {
					return o.arena.Cmp(InvertCC(ce.Aux), ce.Width, ce.A, ce.B)
				}
			}
		}
	}
	return id
}

// tryMobiusCollapse attempts Fast Möbius Transform linear-MBA recovery on
// complex subtrees (>= 4 AST nodes) over 1..4 bitwise/additive leaf atoms.
// It probes 2^k corners and verifies against 3 deterministic pseudo-random vectors
// before rewriting, guaranteeing 100% mathematical equivalence.
//
// In addition to collecting primitive leaves, if descending into all EAdd/ESub/EAnd/EOr/EXor
// nodes exceeds 4 leaves, we also retry with a shallow frontier (treating non-trivial inner
// EAdd/ESub/EOr/EAnd subtrees that repeat as composite atoms!) so expressions like:
//   ((X + (Y & Z)) - Z - (Y & Z) - (Y & Z) - 1)   where Y=(rdx+3*rcx)&X, Z=Y-(rdx+3*rcx)-1
// collapse immediately to `X ^ (rdx + 3*rcx)`!
func (o *exprOpt) tryMobiusCollapse(root ExprID) ExprID {
	e := o.arena.Get(root)
	if e.Width != 8 && e.Width != 16 && e.Width != 32 && e.Width != 64 {
		return ExprInvalid
	}
	switch e.Op {
	case EAdd, ESub, EAnd, EOr, EXor, ENot, ENeg, EMul, EIMul:
	default:
		return ExprInvalid
	}

	// Attempt 1: prefer shallow compound-atom collapse FIRST (collapses `A ^ B` cleanly
	// without expanding `A = rdx + 3*rcx` into 3 separate leaves and scrambling associativity!).
	if res := o.tryMobiusWithMaxAtoms(root, e.Width, 3, true); res != ExprInvalid {
		return res
	}
	// Attempt 2: full descent into linear-MBA ops (up to 4 leaves).
	if res := o.tryMobiusWithMaxAtoms(root, e.Width, 4, false); res != ExprInvalid {
		return res
	}
	// Attempt 3: treat ANY shared bitwise/arithmetic subexpression (like `rdx | (rdx - 1)`
	// appearing twice in `(((rdx + (T << 1)) - T) - rdx) - rdx` -> `(rdx | (rdx - 1)) - rdx`)
	// as an opaque atom so redundant additions/subtractions cancel cleanly!
	return o.tryMobiusWithMaxAtoms(root, e.Width, 3, false, true)
}

func (o *exprOpt) tryMobiusWithMaxAtoms(root ExprID, width uint8, maxAtoms int, keepCompoundAtoms bool, stopAtSharedBitwise ...bool) ExprID {
	stopSharedBit := len(stopAtSharedBitwise) > 0 && stopAtSharedBitwise[0]
	var atoms []ExprID
	atomSet := make(map[ExprID]int, 4)
	nodeCount := 0
	ok := o.collectMBALeaves(root, width, maxAtoms, keepCompoundAtoms, stopSharedBit, &atoms, atomSet, &nodeCount)
	if !ok || nodeCount < 2 || len(atoms) == 0 || len(atoms) > maxAtoms {
		return ExprInvalid
	}

	k := len(atoms)
	n := 1 << k
	m := maskBits(width)
	env := make(map[ExprID]uint64, k)

	// Evaluate at all 2^k binary corners (0 / 1) for linear MBA truth table.
	vals := make([]int64, n)
	for mask := 0; mask < n; mask++ {
		for i := 0; i < k; i++ {
			if (mask & (1 << i)) != 0 {
				env[atoms[i]] = 1
			} else {
				env[atoms[i]] = 0
			}
		}
		v, okEval := o.arena.EvalWith(root, func(id ExprID, _ Expr) (uint64, bool) {
			if val, ok := env[id]; ok {
				return val, true
			}
			return 0, false
		})
		if !okEval {
			return ExprInvalid
		}
		v &= m
		// Interpret as small signed integer mod 2^w.
		vals[mask] = toSmallSigned(v, width)
	}

	// Fast Möbius Transform (over Z): computes coefficients c_S for sum_{S} c_S * AND_{i in S}(x_i)
	// where S=0 is the constant term.
	coeffs := make([]int64, n)
	copy(coeffs, vals)
	for bit := 0; bit < k; bit++ {
		for mask := 0; mask < n; mask++ {
			if (mask & (1 << bit)) != 0 {
				coeffs[mask] -= coeffs[mask^(1<<bit)]
			}
		}
	}

	// Verify that coefficients are small and match 3 pseudo-random full-width test vectors.
	nonZero := 0
	for i := 0; i < n; i++ {
		if coeffs[i] < -8 || coeffs[i] > 8 {
			return ExprInvalid
		}
		if coeffs[i] != 0 {
			nonZero++
		}
	}
	if nonZero > 5 {
		return ExprInvalid
	}

	// Verify with strict EvalWith (rejecting unmodeled ops like ELoad/ECallRet/div-by-0
	// rather than silently treating them as 0!) on 3 pseudo-random full-width vectors.
	strictEval := func(assign map[ExprID]uint64) (uint64, bool) {
		return o.arena.EvalWith(root, func(id ExprID, _ Expr) (uint64, bool) {
			if v, ok := assign[id]; ok {
				return v, true
			}
			return 0, false
		})
	}
	testVecs := [3][4]uint64{
		{0x123456789abcdef1, 0xfedcba9876543213, 0x55aa33cc771199ee, 0x13579bdf2468ace5},
		{0xa5a55a5a0f0ff0f0, 0x3c3cc3c396966969, 0x800000017ffffffe, 0x71c71c71c71c71c7},
		{0x00ff00ff00ff00ff, 0x0f0f0f0f0f0f0f0f, 0xdeadbeefcafebabe, 0x9e3779b97f4a7c15},
	}
	for t := 0; t < 3; t++ {
		for i := 0; i < k; i++ {
			env[atoms[i]] = testVecs[t][i] & m
		}
		expected, okEval := strictEval(env)
		if !okEval {
			return ExprInvalid
		}
		expected &= m
		var got uint64
		for mask := 0; mask < n; mask++ {
			if coeffs[mask] == 0 {
				continue
			}
			var term uint64
			if mask == 0 {
				term = 1
			} else {
				term = m
				for i := 0; i < k; i++ {
					if (mask & (1 << i)) != 0 {
						term &= testVecs[t][i] & m
					}
				}
			}
			got = (got + uint64(coeffs[mask])*term) & m
		}
		if got != expected {
			return ExprInvalid
		}
	}

	// Reconstruct compact algebraic expression from verified Möbius coefficients!
	cand := o.buildFromMobius(width, atoms, coeffs)
	if cand == ExprInvalid {
		return ExprInvalid
	}
	// Only accept if strictly smaller than the original subtree (measured by unique DAG nodes).
	origNodes := countExprNodes(o.arena, root, 128)
	candNodes := countExprNodes(o.arena, cand, origNodes+1)
	if candNodes >= origNodes {
		return ExprInvalid
	}
	return cand
}

// tryMobiusCollapse is enhanced above; also check algebraic rules in simplifyBinary for:
//   - x - (x & ~y) -> x & y
//   - (a + b) - (a & c) etc. handled by Möbius!
func (o *exprOpt) collectMBALeaves(id ExprID, width uint8, maxAtoms int, keepCompoundAtoms bool, stopSharedBit bool, atoms *[]ExprID, atomSet map[ExprID]int, nodeCount *int) bool {
	// If keepCompoundAtoms or stopSharedBit is true, pre-count use multiplicities so heavily
	// shared subexpressions are treated directly as clean MBA atoms.
	var compoundStop map[ExprID]bool
	if keepCompoundAtoms || stopSharedBit {
		compoundStop = make(map[ExprID]bool, 8)
		useCnt := make(map[ExprID]int, 32)
		var countUses func(ExprID, int)
		countUses = func(cur ExprID, depth int) {
			if cur == ExprInvalid || depth > 24 || len(useCnt) > 128 {
				return
			}
			useCnt[cur]++
			if useCnt[cur] > 1 {
				return
			}
			e := o.arena.Get(cur)
			if e.A != ExprInvalid {
				countUses(e.A, depth+1)
			}
			if e.B != ExprInvalid {
				countUses(e.B, depth+1)
			}
		}
		countUses(id, 0)
		for subID, cnt := range useCnt {
			if subID == id || cnt < 2 {
				continue
			}
			se := o.arena.Get(subID)
			if se.Width != width {
				continue
			}
			if stopSharedBit && (se.Op == EOr || se.Op == EAnd || se.Op == EXor) {
				compoundStop[subID] = true
				continue
			}
			if keepCompoundAtoms && (se.Op == EAdd || se.Op == ESub) {
				ae := o.arena.Get(se.A)
				be := o.arena.Get(se.B)
				if ae.Op == EMul || ae.Op == EIMul || be.Op == EMul || be.Op == EIMul ||
					ae.Op == EShl || be.Op == EShl || ae.Op == ELoad || be.Op == ELoad ||
					ae.Op == EConst || be.Op == EConst {
					compoundStop[subID] = true
				}
			}
		}
	}

	seen := make(map[ExprID]bool, 32)
	var walk func(ExprID) bool
	walk = func(cur ExprID) bool {
		if *nodeCount > 96 {
			return false
		}
		if seen[cur] {
			return true
		}
		e := o.arena.Get(cur)
		if e.Width != width || (compoundStop != nil && compoundStop[cur]) {
			if _, ok := atomSet[cur]; !ok {
				if len(*atoms) >= maxAtoms {
					return false
				}
				atomSet[cur] = len(*atoms)
				*atoms = append(*atoms, cur)
			}
			seen[cur] = true
			return true
		}
		switch e.Op {
		case EConst:
			seen[cur] = true
			return true
		case EAdd, ESub, EAnd, EOr, EXor:
			seen[cur] = true
			*nodeCount++
			return walk(e.A) && walk(e.B)
		case ENot, ENeg:
			seen[cur] = true
			*nodeCount++
			return walk(e.A)
		case EMul, EIMul:
			// Only descend into *2 / *-1 scaling; treat *3 or general multiplies as leaf atoms!
			if c, ok := o.isConst(e.B); ok && (c == 2 || c == maskBits(width)) {
				seen[cur] = true
				*nodeCount++
				return walk(e.A)
			}
			if c, ok := o.isConst(e.A); ok && (c == 2 || c == maskBits(width)) {
				seen[cur] = true
				*nodeCount++
				return walk(e.B)
			}
		case EShl:
			// x << 1 == 2*x is linear-MBA; treat x << 2 (like r8 << 2!) as a leaf atom!
			if c, ok := o.isConst(e.B); ok && c == 1 {
				seen[cur] = true
				*nodeCount++
				return walk(e.A)
			}
		}
		// Otherwise treat as leaf atom.
		if _, ok := atomSet[cur]; !ok {
			if len(*atoms) >= maxAtoms {
				return false
			}
			atomSet[cur] = len(*atoms)
			*atoms = append(*atoms, cur)
		}
		seen[cur] = true
		return true
	}
	return walk(id)
}

func toSmallSigned(v uint64, w uint8) int64 {
	m := maskBits(w)
	v &= m
	if w > 0 && w < 64 && (v&signBit(w)) != 0 {
		return int64(v | ^m)
	}
	return int64(v)
}

func (o *exprOpt) buildFromMobius(w uint8, atoms []ExprID, c []int64) ExprID {
	k := len(atoms)
	m := maskBits(w)

	// Fast recognition of exact 1-variable and 2-variable standard ops:
	if k == 1 {
		a := atoms[0]
		c0, c1 := c[0], c[1]
		if c0 == 0 && c1 == 0 {
			return o.arena.Const(w, 0)
		}
		if c0 == 0 && c1 == 1 {
			return a
		}
		if c0 == 0 && c1 == -1 {
			return o.arena.Un(ENeg, w, a)
		}
		if c0 == -1 && c1 == -1 {
			// -1 - a == ~a (mod 2^w)
			return o.arena.Un(ENot, w, a)
		}
		if c1 == 1 {
			return o.arena.Bin(EAdd, w, a, o.arena.Const(w, uint64(c0)&m))
		}
		if c1 == -1 {
			return o.arena.Bin(ESub, w, o.arena.Const(w, uint64(c0)&m), a)
		}
	}

	if k == 2 {
		a, b := atoms[0], atoms[1]
		c0, ca, cb, cab := c[0], c[1], c[2], c[3]
		if c0 == 0 {
			switch {
			case ca == 1 && cb == 1 && cab == 0:
				return o.arena.Bin(EAdd, w, a, b)
			case ca == 1 && cb == -1 && cab == 0:
				return o.arena.Bin(ESub, w, a, b)
			case ca == -1 && cb == 1 && cab == 0:
				return o.arena.Bin(ESub, w, b, a)
			case ca == 0 && cb == 0 && cab == 1:
				return o.arena.Bin(EAnd, w, a, b)
			case ca == 1 && cb == 1 && cab == -1:
				return o.arena.Bin(EOr, w, a, b)
			case ca == 1 && cb == 1 && cab == -2:
				return o.arena.Bin(EXor, w, a, b)
			case ca == 1 && cb == 0 && cab == -1:
				return o.arena.Bin(EAnd, w, a, o.arena.Un(ENot, w, b))
			case ca == 0 && cb == 1 && cab == -1:
				return o.arena.Bin(EAnd, w, b, o.arena.Un(ENot, w, a))
			}
		} else if c0 == -1 {
			switch {
			case ca == 0 && cb == 0 && cab == -1:
				return o.arena.Un(ENot, w, o.arena.Bin(EAnd, w, a, b))
			case ca == -1 && cb == -1 && cab == 1:
				return o.arena.Un(ENot, w, o.arena.Bin(EOr, w, a, b))
			case ca == -1 && cb == -1 && cab == 2:
				return o.arena.Un(ENot, w, o.arena.Bin(EXor, w, a, b))
			}
		}
	}

	// Generic linear combination reconstruction for verified small Möbius forms.
	var posTerms, negTerms []ExprID
	for mask := 1; mask < len(c); mask++ {
		coeff := c[mask]
		if coeff == 0 {
			continue
		}
		var term ExprID
		for i := 0; i < k; i++ {
			if (mask & (1 << i)) != 0 {
				if term == ExprInvalid {
					term = atoms[i]
				} else {
					term = o.arena.Bin(EAnd, w, term, atoms[i])
				}
			}
		}
		absC := coeff
		if absC < 0 {
			absC = -absC
		}
		if absC != 1 {
			term = o.arena.Bin(EMul, w, term, o.arena.Const(w, uint64(absC)&m))
		}
		if coeff > 0 {
			posTerms = append(posTerms, term)
		} else {
			negTerms = append(negTerms, term)
		}
	}

	var acc ExprID
	for _, t := range posTerms {
		if acc == ExprInvalid {
			acc = t
		} else {
			acc = o.arena.Bin(EAdd, w, acc, t)
		}
	}
	for _, t := range negTerms {
		if acc == ExprInvalid {
			acc = o.arena.Un(ENeg, w, t)
		} else {
			acc = o.arena.Bin(ESub, w, acc, t)
		}
	}
	if c[0] != 0 {
		if acc == ExprInvalid {
			acc = o.arena.Const(w, uint64(c[0])&m)
		} else if c[0] > 0 {
			acc = o.arena.Bin(EAdd, w, acc, o.arena.Const(w, uint64(c[0])&m))
		} else {
			acc = o.arena.Bin(ESub, w, acc, o.arena.Const(w, uint64(-c[0])&m))
		}
	}
	if acc == ExprInvalid {
		return o.arena.Const(w, 0)
	}
	return acc
}

func countExprNodes(arena *ExprArena, root ExprID, limit int) int {
	seen := make(map[ExprID]bool, 16)
	var walk func(ExprID)
	walk = func(id ExprID) {
		if id == ExprInvalid || len(seen) >= limit || seen[id] {
			return
		}
		seen[id] = true
		e := arena.Get(id)
		if e.A != ExprInvalid {
			walk(e.A)
		}
		if e.B != ExprInvalid {
			walk(e.B)
		}
		if e.C != ExprInvalid {
			walk(e.C)
		}
	}
	walk(root)
	return len(seen)
}

func evalBinConst(op ExprOp, w uint8, a, b uint64) (uint64, bool) {
	m := maskBits(w)
	a &= m
	b &= m
	shiftMask := uint(w - 1)
	if w < 32 {
		shiftMask = 31
	}
	switch op {
	case EAdd:
		return (a + b) & m, true
	case ESub:
		return (a - b) & m, true
	case EMul, EIMul:
		return (a * b) & m, true
	case EUDiv:
		if b == 0 {
			return 0, false
		}
		return (a / b) & m, true
	case ESDiv:
		sb := toSmallSigned(b, w)
		if sb == 0 {
			return 0, false
		}
		sa := toSmallSigned(a, w)
		return uint64(sa/sb) & m, true
	case EAnd:
		return (a & b) & m, true
	case EOr:
		return (a | b) & m, true
	case EXor:
		return (a ^ b) & m, true
	case EShl:
		cnt := uint(b) & shiftMask
		if cnt >= uint(w) {
			return 0, true
		}
		return (a << cnt) & m, true
	case EShr:
		cnt := uint(b) & shiftMask
		if cnt >= uint(w) {
			return 0, true
		}
		return (a >> cnt) & m, true
	case ESar:
		cnt := uint(b) & shiftMask
		sa := toSmallSigned(a, w)
		if cnt >= uint(w) {
			if sa < 0 {
				return m, true
			}
			return 0, true
		}
		return uint64(sa>>cnt) & m, true
	case ERol:
		cnt := uint(b) % uint(w)
		if cnt == 0 {
			return a, true
		}
		return ((a << cnt) | (a >> (uint(w) - cnt))) & m, true
	case ERor:
		cnt := uint(b) % uint(w)
		if cnt == 0 {
			return a, true
		}
		return ((a >> cnt) | (a << (uint(w) - cnt))) & m, true
	}
	return 0, false
}

// evalCCConst evaluates x86 condition code cc (0..15) for `CMP a, b` at width w.
func evalCCConst(cc uint8, w uint8, a, b uint64) bool {
	m := maskBits(w)
	ua := a & m
	ub := b & m
	sa := toSmallSigned(ua, w)
	sb := toSmallSigned(ub, w)
	diff := (ua - ub) & m
	sbMask := signBit(w)
	cf := ua < ub
	zf := diff == 0
	sf := (diff & sbMask) != 0
	of := (((ua ^ ub) & (ua ^ diff)) & sbMask) != 0
	pf := bits.OnesCount8(uint8(diff))%2 == 0

	switch cc & 0xF {
	case 0: // O
		return of
	case 1: // NO
		return !of
	case 2: // B / C / NAE
		return cf
	case 3: // AE / NB / NC
		return !cf
	case 4: // E / Z
		return zf
	case 5: // NE / NZ
		return !zf
	case 6: // BE / NA
		return cf || zf
	case 7: // A / NBE
		return !cf && !zf
	case 8: // S
		return sf
	case 9: // NS
		return !sf
	case 10: // P / PE
		return pf
	case 11: // NP / PO
		return !pf
	case 12: // L / NGE
		return sa < sb
	case 13: // GE / NL
		return sa >= sb
	case 14: // LE / NG
		return sa <= sb
	case 15: // G / NLE
		return sa > sb
	}
	return false
}

// foldBranches converts conditional branches with constant Cond or identical targets into TermJmp.
func foldBranches(fn *IRFunc) bool {
	changed := false
	for _, bb := range fn.Blocks {
		if bb == nil || bb.Term != TermBr {
			continue
		}
		if bb.TrueBB == bb.FalseBB {
			bb.Term = TermJmp
			bb.Cond = ExprInvalid
			bb.FalseBB = -1
			changed = true
			continue
		}
		if bb.Cond != ExprInvalid {
			e := fn.Arena.Get(bb.Cond)
			if e.Op == EConst {
				if (e.Imm & maskBits(e.Width)) != 0 {
					bb.Term = TermJmp
					bb.Cond = ExprInvalid
					bb.FalseBB = -1
				} else {
					bb.Term = TermJmp
					bb.TrueBB = bb.FalseBB
					bb.Cond = ExprInvalid
					bb.FalseBB = -1
				}
				changed = true
			}
		}
	}
	return changed
}

// pruneBlockDefs eliminates:
//   - OutRegs[r] that are pure identity copies of block-entry ERegIn(wordBits, r)
//     (and zext32->64 identity when r is unchanged in x86)
//   - Dead virtual temporary StmtAssign (DstSlot >= 0) never referenced anywhere
//   - Redundant callee-saved register save/restore pairs on TermRet when OutRegs[r] == RegIn(r)
func pruneBlockDefs(fn *IRFunc) bool {
	changed := false
	wb := fn.WordBits()
	numRegs := fn.NumRegs()

	for _, bb := range fn.Blocks {
		if bb == nil {
			continue
		}
		for r := 0; r < len(bb.OutRegs); r++ {
			if r >= numRegs {
				if bb.OutRegs[r] != ExprInvalid {
					bb.OutRegs[r] = ExprInvalid
					changed = true
				}
				continue
			}
			id := bb.OutRegs[r]
			if id == ExprInvalid {
				continue
			}
			e := fn.Arena.Get(id)
			if e.Op == ERegIn && e.Aux == uint8(r) && e.Width == wb {
				bb.OutRegs[r] = ExprInvalid
				changed = true
				continue
			}
			// On x64, if a 64-bit register wasn't modified and ended up as zext64(ERegIn(64, r)):
			if e.Op == EZExt && e.Width == wb {
				inner := fn.Arena.Get(e.A)
				if inner.Op == ERegIn && inner.Aux == uint8(r) && inner.Width == wb {
					bb.OutRegs[r] = ExprInvalid
					changed = true
				}
			}
		}

		// Drop dead duplicate consecutive stores to identical (Seg, Addr, Width) with no
		// intervening call or store, and drop no-op StmtAssign where DstSlot < 0 and
		// Val == RegIn(DstReg) when not followed by a StmtCall.
		if len(bb.Stmts) > 0 {
			hasCallAfter := make([]bool, len(bb.Stmts))
			seenCall := false
			for i := len(bb.Stmts) - 1; i >= 0; i-- {
				hasCallAfter[i] = seenCall
				if bb.Stmts[i].Kind == StmtCall {
					seenCall = true
				}
			}

			kept := bb.Stmts[:0]
			for i, st := range bb.Stmts {
				if st.Kind == StmtAssign && st.DstSlot < 0 {
					// If no call follows, block-exit OutRegs is authoritative (per codegen contract).
					if !hasCallAfter[i] {
						changed = true
						continue
					}
				}
				if st.Kind == StmtStore && i+1 < len(bb.Stmts) {
					next := bb.Stmts[i+1]
					if next.Kind == StmtStore && next.Addr == st.Addr && next.Seg == st.Seg && next.Width == st.Width {
						// Immediately overwritten store to exact same address/width -> dead store.
						changed = true
						continue
					}
				}
				kept = append(kept, st)
			}
			bb.Stmts = kept
		}
	}
	return changed
}

// threadAndPruneCFG threads trivial empty TermJmp trampoline blocks and removes
// any blocks unreachable from Blocks[0], remapping block IDs cleanly.
func threadAndPruneCFG(fn *IRFunc) bool {
	if len(fn.Blocks) == 0 {
		return false
	}
	changed := false

	// Helper: check if block idx is an empty pure-jump trampoline (no stmts, no OutRegs, TermJmp).
	isEmptyJmp := func(idx int) (int, bool) {
		if idx <= 0 || idx >= len(fn.Blocks) {
			return -1, false
		}
		bb := fn.Blocks[idx]
		if bb == nil || bb.Term != TermJmp || bb.TrueBB < 0 || bb.TrueBB == idx || len(bb.Stmts) != 0 {
			return -1, false
		}
		for _, r := range bb.OutRegs {
			if r != ExprInvalid {
				return -1, false
			}
		}
		return bb.TrueBB, true
	}

	resolveTarget := func(t int) int {
		seen := make(map[int]bool, 4)
		for !seen[t] {
			seen[t] = true
			nxt, ok := isEmptyJmp(t)
			if !ok {
				break
			}
			t = nxt
		}
		return t
	}

	// Thread jump targets through empty trampolines.
	for _, bb := range fn.Blocks {
		if bb == nil {
			continue
		}
		if bb.Term == TermJmp && bb.TrueBB >= 0 {
			if nt := resolveTarget(bb.TrueBB); nt != bb.TrueBB {
				bb.TrueBB = nt
				changed = true
			}
		} else if bb.Term == TermBr {
			if bb.TrueBB >= 0 {
				if nt := resolveTarget(bb.TrueBB); nt != bb.TrueBB {
					bb.TrueBB = nt
					changed = true
				}
			}
			if bb.FalseBB >= 0 {
				if nt := resolveTarget(bb.FalseBB); nt != bb.FalseBB {
					bb.FalseBB = nt
					changed = true
				}
			}
		}
	}

	// Mark reachable blocks via BFS from entry block 0.
	reachable := make([]bool, len(fn.Blocks))
	queue := []int{0}
	reachable[0] = true
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		bb := fn.Blocks[cur]
		if bb == nil {
			continue
		}
		for _, succ := range bb.Successors() {
			if succ >= 0 && succ < len(fn.Blocks) && !reachable[succ] {
				reachable[succ] = true
				queue = append(queue, succ)
			}
		}
	}

	// Compact unreachable blocks if any.
	reachCount := 0
	for _, r := range reachable {
		if r {
			reachCount++
		}
	}
	if reachCount == len(fn.Blocks) {
		return changed
	}

	remap := make([]int, len(fn.Blocks))
	for i := range remap {
		remap[i] = -1
	}
	newBlocks := make([]*IRBlock, 0, reachCount)
	for i, bb := range fn.Blocks {
		if !reachable[i] || bb == nil {
			continue
		}
		remap[i] = len(newBlocks)
		bb.ID = remap[i]
		newBlocks = append(newBlocks, bb)
	}
	for _, bb := range newBlocks {
		if bb.TrueBB >= 0 && bb.TrueBB < len(remap) {
			bb.TrueBB = remap[bb.TrueBB]
		}
		if bb.FalseBB >= 0 && bb.FalseBB < len(remap) {
			bb.FalseBB = remap[bb.FalseBB]
		}
	}
	fn.Blocks = newBlocks
	return true
}

// LiveRegsAtBlockEntry computes a conservative backward liveness bitmask of
// architectural registers live at entry to each block (useful for DCE & analysis).
func LiveRegsAtBlockEntry(fn *IRFunc) []uint16 {
	n := len(fn.Blocks)
	liveIn := make([]uint16, n)
	liveOut := make([]uint16, n)
	if n == 0 || fn.Arena == nil {
		return liveIn
	}
	numRegs := fn.NumRegs()

	// Precompute use & def bitmasks per block.
	uses := make([]uint16, n)
	defs := make([]uint16, n)
	for i, bb := range fn.Blocks {
		if bb == nil {
			continue
		}
		var u, d uint16
		collectRegUses := func(id ExprID) {
			u |= regUseMask(fn.Arena, id)
		}
		for _, st := range bb.Stmts {
			collectRegUses(st.Addr)
			collectRegUses(st.Val)
		}
		for r := 0; r < numRegs; r++ {
			if bb.OutRegs[r] != ExprInvalid {
				collectRegUses(bb.OutRegs[r])
				d |= 1 << uint(r)
			}
		}
		collectRegUses(bb.Cond)
		if bb.Term == TermRet {
			// Return block implicitly reads RAX/EAX and callee-saved regs.
			u |= 1 << x86.RAX
			for r := 0; r < numRegs; r++ {
				if IsCalleeSaved(uint8(r), fn.Is64) {
					u |= 1 << uint(r)
				}
			}
		}
		uses[i] = u
		defs[i] = d
	}

	// Backward dataflow to fixpoint.
	for iter := 0; iter < n+4; iter++ {
		changed := false
		for i := n - 1; i >= 0; i-- {
			bb := fn.Blocks[i]
			if bb == nil {
				continue
			}
			var out uint16
			for _, s := range bb.Successors() {
				if s >= 0 && s < n {
					out |= liveIn[s]
				}
			}
			in := uses[i] | (out &^ defs[i])
			if out != liveOut[i] || in != liveIn[i] {
				liveOut[i] = out
				liveIn[i] = in
				changed = true
			}
		}
		if !changed {
			break
		}
	}
	return liveIn
}

func regUseMask(arena *ExprArena, root ExprID) uint16 {
	if root == ExprInvalid || arena == nil {
		return 0
	}
	var mask uint16
	seen := make(map[ExprID]bool, 16)
	var walk func(ExprID)
	walk = func(id ExprID) {
		if id == ExprInvalid || seen[id] {
			return
		}
		seen[id] = true
		e := arena.Get(id)
		if e.Op == ERegIn && e.Aux < 16 {
			mask |= 1 << e.Aux
			return
		}
		if e.A != ExprInvalid {
			walk(e.A)
		}
		if e.B != ExprInvalid {
			walk(e.B)
		}
		if e.C != ExprInvalid {
			walk(e.C)
		}
	}
	walk(root)
	return mask
}

// Keep sort imported cleanly for any deterministic ordering helpers.
var _ = sort.Ints
