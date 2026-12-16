package devirt

import (
	"fmt"
	"math/bits"
	"strings"
)

// ExprArena stores hash-consed, simplified symbolic expressions in a flat slice.
// Structural equality between any two expressions in the same arena is O(1) (id1 == id2).
type ExprArena struct {
	nodes  []Expr
	intern map[Expr]ExprID
}

// NewExprArena creates a fresh arena pre-seeded with ExprInvalid at index 0.
func NewExprArena() *ExprArena {
	return &ExprArena{
		nodes:  make([]Expr, 1, 256),
		intern: make(map[Expr]ExprID, 256),
	}
}

// Len returns the number of nodes in the arena (including ExprInvalid at index 0).
func (a *ExprArena) Len() int {
	return len(a.nodes)
}

// Get returns the Expr node for id (or zero Expr if out of bounds).
func (a *ExprArena) Get(id ExprID) Expr {
	if int(id) >= len(a.nodes) {
		return Expr{}
	}
	return a.nodes[id]
}

// IsConst returns (val, true) if id is a constant node.
func (a *ExprArena) IsConst(id ExprID) (uint64, bool) {
	if id == ExprInvalid || int(id) >= len(a.nodes) {
		return 0, false
	}
	e := a.nodes[id]
	if e.Op == EConst {
		return e.Imm, true
	}
	return 0, false
}

const maxArenaNodes = 250000

func (a *ExprArena) put(e Expr) ExprID {
	if id, ok := a.intern[e]; ok {
		return id
	}
	if len(a.nodes) >= maxArenaNodes {
		// Prevent runaway symbolic explosion from exhausting memory.
		return ExprInvalid
	}
	id := ExprID(len(a.nodes))
	a.nodes = append(a.nodes, e)
	a.intern[e] = id
	return id
}

// MaskFor returns the low-bit mask for width bits (8, 16, 32, 64).
func MaskFor(w uint8) uint64 {
	if w >= 64 {
		return ^uint64(0)
	}
	if w == 0 {
		return 0
	}
	return (uint64(1) << w) - 1
}

// SignExtend sign-extends v from `from` bits to `to` bits.
func SignExtend(v uint64, from, to uint8) uint64 {
	if from == 0 {
		return 0
	}
	v &= MaskFor(from)
	if from < 64 && (v&(uint64(1)<<(from-1))) != 0 {
		v |= ^MaskFor(from)
	}
	return v & MaskFor(to)
}

func normalizeWidth(w uint8) uint8 {
	switch w {
	case 8, 16, 32, 64:
		return w
	default:
		if w == 0 || w > 32 {
			return 64
		}
		if w <= 8 {
			return 8
		}
		if w <= 16 {
			return 16
		}
		return 32
	}
}

// Const returns an interned constant node masked to width w.
func (a *ExprArena) Const(w uint8, v uint64) ExprID {
	w = normalizeWidth(w)
	return a.put(Expr{Op: EConst, Width: w, Imm: v & MaskFor(w)})
}

// RegIn returns an interned architectural register input node (value at block entry).
func (a *ExprArena) RegIn(w uint8, reg uint8) ExprID {
	w = normalizeWidth(w)
	return a.put(Expr{Op: ERegIn, Width: w, Aux: reg})
}

// StackIn returns an interned caller-stack input node at [func_entry_SP + off].
func (a *ExprArena) StackIn(w uint8, off int64) ExprID {
	w = normalizeWidth(w)
	return a.put(Expr{Op: EStackIn, Width: w, Imm: uint64(off)})
}

// CallRet returns an interned post-call register value for 0-based StmtCall index callIdx.
func (a *ExprArena) CallRet(w uint8, callIdx uint32, reg uint8) ExprID {
	w = normalizeWidth(w)
	return a.put(Expr{Op: ECallRet, Width: w, Aux: reg, Imm: uint64(callIdx)})
}

// Load returns an interned memory load node of width w bits from addr with segment seg.
func (a *ExprArena) Load(w uint8, addr ExprID, seg uint8) ExprID {
	w = normalizeWidth(w)
	return a.put(Expr{Op: ELoad, Width: w, Aux: seg, A: addr})
}

// Select returns an interned conditional select (if cond != 0 then t else f).
func (a *ExprArena) Select(w uint8, cond, t, f ExprID) ExprID {
	w = normalizeWidth(w)
	if t == f {
		return t
	}
	if cv, ok := a.IsConst(cond); ok {
		if cv != 0 {
			return t
		}
		return f
	}
	// Select(cmp, 0, 1) -> Cmp(InvertCC(cmp))
	ce := a.Get(cond)
	if ce.Op == ECmp {
		if tv, tok := a.IsConst(t); tok {
			if fv, fok := a.IsConst(f); fok {
				if tv == 1 && fv == 0 {
					return a.Cmp(ce.Aux, w, ce.A, ce.B)
				}
				if tv == 0 && fv == 1 {
					return a.Cmp(InvertCC(ce.Aux), w, ce.A, ce.B)
				}
			}
		}
	}
	return a.put(Expr{Op: ESelect, Width: w, A: cond, B: t, C: f})
}

// Cmp returns an interned comparison expression computing (x <cc> y) -> 0 or 1.
// Aux stores standard x86 condition code 0..15; comparison width is taken from x's width.
func (a *ExprArena) Cmp(cc uint8, w uint8, x, y ExprID) ExprID {
	cc &= 0x0F
	if w == 0 {
		w = 8
	} else {
		w = normalizeWidth(w)
	}
	cmpW := a.Get(x).Width
	if cmpW == 0 {
		cmpW = w
	}
	// Constant fold when both sides are constants.
	if xv, xok := a.IsConst(x); xok {
		if yv, yok := a.IsConst(y); yok {
			if evalCmpCC(cc, cmpW, xv, yv) {
				return a.Const(w, 1)
			}
			return a.Const(w, 0)
		}
	}
	// Reflexive comparison: CMP x, x => diff=0 (ZF=1, CF=0, OF=0, SF=0, PF=1).
	if x == y && x != ExprInvalid {
		if evalCmpCC(cc, cmpW, 0, 0) {
			return a.Const(w, 1)
		}
		return a.Const(w, 0)
	}
	// Push Cmp against a constant inside ESelect(cond, const1, const2)!
	if yv, yok := a.IsConst(y); yok {
		xe := a.Get(x)
		if xe.Op == ESelect {
			if tv, tok := a.IsConst(xe.B); tok {
				if fv, fok := a.IsConst(xe.C); fok {
					rT := evalCmpCC(cc, cmpW, tv, yv)
					rF := evalCmpCC(cc, cmpW, fv, yv)
					if rT == rF {
						if rT {
							return a.Const(w, 1)
						}
						return a.Const(w, 0)
					}
					if rT && !rF {
						return a.Select(w, xe.A, a.Const(w, 1), a.Const(w, 0))
					}
					return a.Select(w, xe.A, a.Const(w, 0), a.Const(w, 1))
				}
			}
		}
	}

	// Simplify equality / inequality against 0.
	if yv, yok := a.IsConst(y); yok && (cc == 4 || cc == 5) {
		xe := a.Get(x)
		if yv == 0 {
			switch xe.Op {
			case ESub, EXor:
				return a.Cmp(cc, w, xe.A, xe.B)
			case EAdd:
				if cv, cok := a.IsConst(xe.B); cok {
					return a.Cmp(cc, w, xe.A, a.Const(cmpW, (-cv)&MaskFor(cmpW)))
				}
			case ENeg:
				return a.Cmp(cc, w, xe.A, a.Const(cmpW, 0))
			}
		} else {
			if xe.Op == EAdd {
				if cv, cok := a.IsConst(xe.B); cok {
					return a.Cmp(cc, w, xe.A, a.Const(cmpW, (yv-cv)&MaskFor(cmpW)))
				}
			}
			if xe.Op == EXor {
				if cv, cok := a.IsConst(xe.B); cok {
					return a.Cmp(cc, w, xe.A, a.Const(cmpW, (yv^cv)&MaskFor(cmpW)))
				}
			}
			if xe.Op == ENot {
				return a.Cmp(cc, w, xe.A, a.Const(cmpW, (^yv)&MaskFor(cmpW)))
			}
		}
		// Cmp(EQ, ECmp(c, a, b), 0) -> ECmp(InvertCC(c), a, b)
		if xe.Op == ECmp {
			if yv == 0 {
				if cc == 4 {
					return a.Cmp(InvertCC(xe.Aux), w, xe.A, xe.B)
				}
				return a.Cmp(xe.Aux, w, xe.A, xe.B)
			}
			if yv == 1 {
				if cc == 4 {
					return a.Cmp(xe.Aux, w, xe.A, xe.B)
				}
				return a.Cmp(InvertCC(xe.Aux), w, xe.A, xe.B)
			}
		}
	}
	return a.put(Expr{Op: ECmp, Width: w, Aux: cc, A: x, B: y})
}

// Un constructs and algebraically simplifies a unary expression.
func (a *ExprArena) Un(op ExprOp, w uint8, x ExprID) ExprID {
	w = normalizeWidth(w)
	m := MaskFor(w)
	xe := a.Get(x)

	if xe.Op == EConst {
		switch op {
		case ENot:
			return a.Const(w, ^xe.Imm)
		case ENeg:
			return a.Const(w, -xe.Imm)
		case EZExt:
			return a.Const(w, xe.Imm&MaskFor(xe.Width))
		case ESExt:
			return a.Const(w, SignExtend(xe.Imm, xe.Width, w))
		case ETrunc:
			return a.Const(w, xe.Imm&m)
		}
	}

	// Push unary ops inside ESelect(cond, const1, const2) so VMP branchless flag-LUT chains
	// collapse immediately instead of nesting!
	if xe.Op == ESelect {
		if _, tok := a.IsConst(xe.B); tok {
			if _, fok := a.IsConst(xe.C); fok {
				return a.Select(w, xe.A, a.Un(op, w, xe.B), a.Un(op, w, xe.C))
			}
		}
	}

	switch op {
	case ENot:
		if xe.Op == ENot {
			return xe.A
		}
		if xe.Op == ENeg {
			// ~(-y) = y - 1
			return a.Bin(EAdd, w, xe.A, a.Const(w, ^uint64(0)))
		}
		if xe.Op == EXor {
			if cv, ok := a.IsConst(xe.B); ok {
				return a.Bin(EXor, w, xe.A, a.Const(w, ^cv))
			}
		}
		if xe.Op == EAdd {
			// ~(~p + q) == p - q (classic VMP vSub pattern!)
			ae := a.Get(xe.A)
			be := a.Get(xe.B)
			if ae.Op == ENot {
				return a.Bin(ESub, w, ae.A, xe.B)
			}
			if be.Op == ENot {
				return a.Bin(ESub, w, be.A, xe.A)
			}
			// ~(p + (-1)) = ~(p - 1) = -p
			if be.Op == EConst && be.Imm == m {
				return a.Un(ENeg, w, xe.A)
			}
		}
	case ENeg:
		if xe.Op == ENeg {
			return xe.A
		}
		if xe.Op == ESub {
			return a.Bin(ESub, w, xe.B, xe.A)
		}
		if xe.Op == ENot {
			// -(~y) = y + 1
			return a.Bin(EAdd, w, xe.A, a.Const(w, 1))
		}
	case EZExt:
		if xe.Width == w {
			return x
		}
		if xe.Width > w {
			return a.Un(ETrunc, w, x)
		}
		if xe.Op == EZExt {
			return a.Un(EZExt, w, xe.A)
		}
	case ESExt:
		if xe.Width == w {
			return x
		}
		if xe.Width > w {
			return a.Un(ETrunc, w, x)
		}
		if xe.Op == ESExt {
			return a.Un(ESExt, w, xe.A)
		}
	case ETrunc:
		if xe.Width == w {
			return x
		}
		if xe.Width < w {
			return a.Un(EZExt, w, x)
		}
		switch xe.Op {
		case ETrunc:
			return a.Un(ETrunc, w, xe.A)
		case EZExt:
			srcW := a.Get(xe.A).Width
			if srcW == w {
				return xe.A
			}
			if srcW > w {
				return a.Un(ETrunc, w, xe.A)
			}
			return a.Un(EZExt, w, xe.A)
		case ESExt:
			srcW := a.Get(xe.A).Width
			if srcW == w {
				return xe.A
			}
			if srcW > w {
				return a.Un(ETrunc, w, xe.A)
			}
			return a.Un(ESExt, w, xe.A)
		case EAnd:
			if cv, ok := a.IsConst(xe.B); ok {
				if (cv & m) == m {
					return a.Un(ETrunc, w, xe.A)
				}
				if (cv & m) == 0 {
					return a.Const(w, 0)
				}
			}
		case EOr:
			// Trunc(w, (hi_masked) | ZExt(big, lo)) -> lo (partial register read after write)
			if a.lowBitsZero(xe.A, w) {
				return a.Un(ETrunc, w, xe.B)
			}
			if a.lowBitsZero(xe.B, w) {
				return a.Un(ETrunc, w, xe.A)
			}
		case EXor:
			if a.lowBitsZero(xe.A, w) {
				return a.Un(ETrunc, w, xe.B)
			}
			if a.lowBitsZero(xe.B, w) {
				return a.Un(ETrunc, w, xe.A)
			}
		case EShl:
			if sv, ok := a.IsConst(xe.B); ok && sv >= uint64(w) {
				return a.Const(w, 0)
			}
		}
	}
	return a.put(Expr{Op: op, Width: w, A: x})
}

// lowBitsZero returns true if the lowest w bits of id are provably 0.
func (a *ExprArena) lowBitsZero(id ExprID, w uint8) bool {
	m := MaskFor(w)
	e := a.Get(id)
	switch e.Op {
	case EConst:
		return (e.Imm & m) == 0
	case EAnd:
		if cv, ok := a.IsConst(e.B); ok && (cv&m) == 0 {
			return true
		}
		return a.lowBitsZero(e.A, w) || a.lowBitsZero(e.B, w)
	case EShl:
		if sv, ok := a.IsConst(e.B); ok && sv >= uint64(w) {
			return true
		}
	case EOr, EXor:
		return a.lowBitsZero(e.A, w) && a.lowBitsZero(e.B, w)
	}
	return false
}

// highBitsZeroFrom returns true if all bits >= fromBit in id are provably 0.
func (a *ExprArena) highBitsZeroFrom(id ExprID, fromBit uint8) bool {
	if fromBit >= 64 {
		return true
	}
	e := a.Get(id)
	switch e.Op {
	case EConst:
		return (e.Imm >> fromBit) == 0
	case EZExt:
		return a.Get(e.A).Width <= fromBit
	case EAnd:
		if cv, ok := a.IsConst(e.B); ok && (cv>>fromBit) == 0 {
			return true
		}
		return a.highBitsZeroFrom(e.A, fromBit) || a.highBitsZeroFrom(e.B, fromBit)
	case EOr, EXor:
		return a.highBitsZeroFrom(e.A, fromBit) && a.highBitsZeroFrom(e.B, fromBit)
	}
	return false
}

func isCommutative(op ExprOp) bool {
	switch op {
	case EAdd, EMul, EIMul, EAnd, EOr, EXor:
		return true
	default:
		return false
	}
}

func isPow2(v uint64) (uint8, bool) {
	if v != 0 && (v&(v-1)) == 0 {
		return uint8(bits.TrailingZeros64(v)), true
	}
	return 0, false
}

// Bin constructs and algebraically simplifies a binary expression.
func (a *ExprArena) Bin(op ExprOp, w uint8, x, y ExprID) ExprID {
	w = normalizeWidth(w)
	m := MaskFor(w)

	// Canonicalize commutative operand order: constants always on RHS, otherwise x <= y.
	if isCommutative(op) {
		xe := a.Get(x)
		ye := a.Get(y)
		if xe.Op == EConst && ye.Op != EConst {
			x, y = y, x
		} else if xe.Op != EConst && ye.Op != EConst && x > y {
			x, y = y, x
		}
	}

	xe := a.Get(x)
	ye := a.Get(y)

	// Full constant folding.
	if xe.Op == EConst && ye.Op == EConst {
		xv, yv := xe.Imm&m, ye.Imm&m
		switch op {
		case EAdd:
			return a.Const(w, xv+yv)
		case ESub:
			return a.Const(w, xv-yv)
		case EMul, EIMul:
			return a.Const(w, xv*yv)
		case EUDiv:
			if yv != 0 {
				return a.Const(w, xv/yv)
			}
		case ESDiv:
			sy := int64(SignExtend(yv, w, 64))
			if sy != 0 {
				sx := int64(SignExtend(xv, w, 64))
				if !(sx == -1<<(w-1) && sy == -1) {
					return a.Const(w, uint64(sx/sy))
				}
			}
		case EAnd:
			return a.Const(w, xv&yv)
		case EOr:
			return a.Const(w, xv|yv)
		case EXor:
			return a.Const(w, xv^yv)
		case EShl:
			s := uint(yv & uint64(w-1))
			if w < 32 {
				s = uint(yv & 31)
			}
			return a.Const(w, xv<<s)
		case EShr:
			s := uint(yv & uint64(w-1))
			if w < 32 {
				s = uint(yv & 31)
			}
			return a.Const(w, xv>>s)
		case ESar:
			s := uint(yv & uint64(w-1))
			if w < 32 {
				s = uint(yv & 31)
			}
			sx := int64(SignExtend(xv, w, 64))
			return a.Const(w, uint64(sx>>s))
		case ERol:
			s := uint(yv) % uint(w)
			return a.Const(w, (xv<<s)|(xv>>(uint(w)-s)))
		case ERor:
			s := uint(yv) % uint(w)
			return a.Const(w, (xv>>s)|(xv<<(uint(w)-s)))
		}
	}

	// Push binary ops with a constant operand inside ESelect(cond, const1, const2)!
	// This immediately collapses VMP 3.12's branchless vJmp chains like:
	//   `(((cond ? -1 : ~0x40) ^ ~0x40) == 0)` -> `~cond`, and
	//   `0x1401446af + (cond ? -0x129ffa : 0)` -> `cond ? 0x14001a6b5 : 0x1401446af`!
	if xe.Op == ESelect && ye.Op == EConst {
		if _, tok := a.IsConst(xe.B); tok {
			if _, fok := a.IsConst(xe.C); fok {
				return a.Select(w, xe.A, a.Bin(op, w, xe.B, y), a.Bin(op, w, xe.C, y))
			}
		}
	}
	if ye.Op == ESelect && xe.Op == EConst {
		if _, tok := a.IsConst(ye.B); tok {
			if _, fok := a.IsConst(ye.C); fok {
				return a.Select(w, ye.A, a.Bin(op, w, x, ye.B), a.Bin(op, w, x, ye.C))
			}
		}
	}
	if xe.Op == ESelect && ye.Op == ESelect && xe.A == ye.A {
		if _, tok1 := a.IsConst(xe.B); tok1 {
			if _, fok1 := a.IsConst(xe.C); fok1 {
				if _, tok2 := a.IsConst(ye.B); tok2 {
					if _, fok2 := a.IsConst(ye.C); fok2 {
						return a.Select(w, xe.A, a.Bin(op, w, xe.B, ye.B), a.Bin(op, w, xe.C, ye.C))
					}
				}
			}
		}
	}

	switch op {
	case EAdd:
		if ye.Op == EConst {
			if ye.Imm == 0 {
				return x
			}
			// (p + c1) + c2 -> p + (c1 + c2)
			if xe.Op == EAdd {
				if c1, ok := a.IsConst(xe.B); ok {
					return a.Bin(EAdd, w, xe.A, a.Const(w, c1+ye.Imm))
				}
			}
			// (p - c1) + c2 -> p + (c2 - c1)
			if xe.Op == ESub {
				if c1, ok := a.IsConst(xe.B); ok {
					return a.Bin(EAdd, w, xe.A, a.Const(w, ye.Imm-c1))
				}
			}
			// (~p) + 1 -> -p
			if xe.Op == ENot && ye.Imm == 1 {
				return a.Un(ENeg, w, xe.A)
			}
		}
		// x + (~x) -> -1
		if (ye.Op == ENot && ye.A == x) || (xe.Op == ENot && xe.A == y) {
			return a.Const(w, m)
		}
		// (p - y) + y -> p
		if xe.Op == ESub && xe.B == y {
			return xe.A
		}
		if ye.Op == ESub && ye.B == x {
			return ye.A
		}
		// x + (-y) -> x - y
		if ye.Op == ENeg {
			return a.Bin(ESub, w, x, ye.A)
		}
		if xe.Op == ENeg {
			return a.Bin(ESub, w, y, xe.A)
		}
		// x + x -> x << 1
		if x == y {
			return a.Bin(EShl, w, x, a.Const(w, 1))
		}
		// x + (x << 1) -> x * 3
		if ye.Op == EShl && ye.A == x {
			if sv, ok := a.IsConst(ye.B); ok && sv == 1 {
				return a.Bin(EMul, w, x, a.Const(w, 3))
			}
		}
		if xe.Op == EShl && xe.A == y {
			if sv, ok := a.IsConst(xe.B); ok && sv == 1 {
				return a.Bin(EMul, w, y, a.Const(w, 3))
			}
		}
		// Linear MBA: (p | q) + (p & q) -> p + q
		if xe.Op == EAnd && ye.Op == EOr && xe.A == ye.A && xe.B == ye.B {
			return a.Bin(EAdd, w, xe.A, xe.B)
		}
		if xe.Op == EOr && ye.Op == EAnd && xe.A == ye.A && xe.B == ye.B {
			return a.Bin(EAdd, w, xe.A, xe.B)
		}
		// Linear MBA: (p ^ q) + ((p & q) << 1) -> p + q
		if xe.Op == EXor && ye.Op == EShl {
			if sv, ok := a.IsConst(ye.B); ok && sv == 1 {
				andE := a.Get(ye.A)
				if andE.Op == EAnd && andE.A == xe.A && andE.B == xe.B {
					return a.Bin(EAdd, w, xe.A, xe.B)
				}
			}
		}
		if ye.Op == EXor && xe.Op == EShl {
			if sv, ok := a.IsConst(xe.B); ok && sv == 1 {
				andE := a.Get(xe.A)
				if andE.Op == EAnd && andE.A == ye.A && andE.B == ye.B {
					return a.Bin(EAdd, w, ye.A, ye.B)
				}
			}
		}

	case ESub:
		if ye.Op == EConst {
			if ye.Imm == 0 {
				return x
			}
			// Canonicalize x - c to x + (-c) so chained offsets fold cleanly!
			return a.Bin(EAdd, w, x, a.Const(w, -ye.Imm))
		}
		if xe.Op == EConst {
			if xe.Imm == 0 {
				return a.Un(ENeg, w, y)
			}
			if xe.Imm == m {
				// (-1) - y == ~y
				return a.Un(ENot, w, y)
			}
		}
		if x == y {
			return a.Const(w, 0)
		}
		// (a + b) - a -> b, (a + b) - b -> a
		if xe.Op == EAdd {
			if xe.A == y {
				return xe.B
			}
			if xe.B == y {
				return xe.A
			}
		}
		// x - (-y) -> x + y
		if ye.Op == ENeg {
			return a.Bin(EAdd, w, x, ye.A)
		}
		// Linear MBA: (p | q) - (p & q) -> p ^ q
		if xe.Op == EOr && ye.Op == EAnd && xe.A == ye.A && xe.B == ye.B {
			return a.Bin(EXor, w, xe.A, xe.B)
		}
		// Linear MBA: (p + q) - ((p & q) << 1) -> p ^ q
		if xe.Op == EAdd && ye.Op == EShl {
			if sv, ok := a.IsConst(ye.B); ok && sv == 1 {
				andE := a.Get(ye.A)
				if andE.Op == EAnd && andE.A == xe.A && andE.B == xe.B {
					return a.Bin(EXor, w, xe.A, xe.B)
				}
			}
		}

	case EMul, EIMul:
		if ye.Op == EConst {
			if ye.Imm == 0 {
				return a.Const(w, 0)
			}
			if ye.Imm == 1 {
				return x
			}
			if ye.Imm == m {
				return a.Un(ENeg, w, x)
			}
			if shift, ok := isPow2(ye.Imm); ok && shift < w {
				return a.Bin(EShl, w, x, a.Const(w, uint64(shift)))
			}
			if xe.Op == EMul || xe.Op == EIMul {
				if c1, ok := a.IsConst(xe.B); ok {
					return a.Bin(op, w, xe.A, a.Const(w, c1*ye.Imm))
				}
			}
		}

	case EUDiv, ESDiv:
		if ye.Op == EConst && ye.Imm == 1 {
			return x
		}

	case EAnd:
		if ye.Op == EConst {
			if ye.Imm == 0 {
				return a.Const(w, 0)
			}
			if ye.Imm == m {
				return x
			}
			if xe.Op == EAnd {
				if c1, ok := a.IsConst(xe.B); ok {
					return a.Bin(EAnd, w, xe.A, a.Const(w, c1&ye.Imm))
				}
			}
			if xe.Op == EZExt {
				srcMask := MaskFor(a.Get(xe.A).Width)
				if (ye.Imm & srcMask) == srcMask {
					return x
				}
			}
			// ((p & c1) | q) & c2 where (c1 & c2) == 0 -> q & c2
			if xe.Op == EOr {
				if a.maskDisjoint(xe.A, ye.Imm) {
					return a.Bin(EAnd, w, xe.B, y)
				}
				if a.maskDisjoint(xe.B, ye.Imm) {
					return a.Bin(EAnd, w, xe.A, y)
				}
			}
		}
		if x == y {
			return x
		}
		// x & (~x) -> 0
		if (ye.Op == ENot && ye.A == x) || (xe.Op == ENot && xe.A == y) {
			return a.Const(w, 0)
		}
		// De Morgan: (~p) & (~q) -> ~(p | q) — collapses VMP vNor/vNand chains!
		if xe.Op == ENot && ye.Op == ENot {
			return a.Un(ENot, w, a.Bin(EOr, w, xe.A, ye.A))
		}
		// Absorption: (p | q) & p -> p
		if xe.Op == EOr && (xe.A == y || xe.B == y) {
			return y
		}
		if ye.Op == EOr && (ye.A == x || ye.B == x) {
			return x
		}
		// Idempotence: (p & q) & p -> p & q
		if xe.Op == EAnd && (xe.A == y || xe.B == y) {
			return x
		}
		if ye.Op == EAnd && (ye.A == x || ye.B == x) {
			return y
		}

	case EOr:
		if ye.Op == EConst {
			if ye.Imm == 0 {
				return x
			}
			if ye.Imm == m {
				return a.Const(w, m)
			}
			if xe.Op == EOr {
				if c1, ok := a.IsConst(xe.B); ok {
					return a.Bin(EOr, w, xe.A, a.Const(w, c1|ye.Imm))
				}
			}
		}
		if x == y {
			return x
		}
		// x | (~x) -> -1
		if (ye.Op == ENot && ye.A == x) || (xe.Op == ENot && xe.A == y) {
			return a.Const(w, m)
		}
		// De Morgan: (~p) | (~q) -> ~(p & q) — collapses VMP vNand/vNor chains!
		if xe.Op == ENot && ye.Op == ENot {
			return a.Un(ENot, w, a.Bin(EAnd, w, xe.A, ye.A))
		}
		// Absorption: (p & q) | p -> p
		if xe.Op == EAnd && (xe.A == y || xe.B == y) {
			return y
		}
		if ye.Op == EAnd && (ye.A == x || ye.B == x) {
			return x
		}
		// Combining masks: (p & c1) | (p & c2) -> p & (c1 | c2)
		if xe.Op == EAnd && ye.Op == EAnd && xe.A == ye.A {
			if c1, ok1 := a.IsConst(xe.B); ok1 {
				if c2, ok2 := a.IsConst(ye.B); ok2 {
					return a.Bin(EAnd, w, xe.A, a.Const(w, c1|c2))
				}
			}
		}

	case EXor:
		if ye.Op == EConst {
			if ye.Imm == 0 {
				return x
			}
			if ye.Imm == m {
				return a.Un(ENot, w, x)
			}
			if xe.Op == EXor {
				if c1, ok := a.IsConst(xe.B); ok {
					return a.Bin(EXor, w, xe.A, a.Const(w, c1^ye.Imm))
				}
			}
		}
		if x == y {
			return a.Const(w, 0)
		}
		if (ye.Op == ENot && ye.A == x) || (xe.Op == ENot && xe.A == y) {
			return a.Const(w, m)
		}
		// (~p) ^ (~q) -> p ^ q
		if xe.Op == ENot && ye.Op == ENot {
			return a.Bin(EXor, w, xe.A, ye.A)
		}
		// (p ^ q) ^ q -> p
		if xe.Op == EXor {
			if xe.A == y {
				return xe.B
			}
			if xe.B == y {
				return xe.A
			}
		}
		if ye.Op == EXor {
			if ye.A == x {
				return ye.B
			}
			if ye.B == x {
				return ye.A
			}
		}

	case EShl:
		if ye.Op == EConst {
			s := ye.Imm & uint64(w-1)
			if w < 32 {
				s = ye.Imm & 31
			}
			if s == 0 {
				return x
			}
			if s >= uint64(w) {
				return a.Const(w, 0)
			}
			if xe.Op == EShl {
				if s1, ok := a.IsConst(xe.B); ok {
					ns := s1 + s
					if ns >= uint64(w) {
						return a.Const(w, 0)
					}
					return a.Bin(EShl, w, xe.A, a.Const(w, ns))
				}
			}
		}

	case EShr:
		if ye.Op == EConst {
			s := ye.Imm & uint64(w-1)
			if w < 32 {
				s = ye.Imm & 31
			}
			if s == 0 {
				return x
			}
			if s >= uint64(w) {
				return a.Const(w, 0)
			}
			if a.highBitsZeroFrom(x, uint8(s)) {
				return a.Const(w, 0)
			}
			if xe.Op == EShr {
				if s1, ok := a.IsConst(xe.B); ok {
					ns := s1 + s
					if ns >= uint64(w) {
						return a.Const(w, 0)
					}
					return a.Bin(EShr, w, xe.A, a.Const(w, ns))
				}
			}
			// Shr(Or(low, Shl(v, s)), s) -> Shr(Shl(v, s), s) when low has no bits >= s
			if xe.Op == EOr {
				if a.highBitsZeroFrom(xe.A, uint8(s)) {
					return a.Bin(EShr, w, xe.B, y)
				}
				if a.highBitsZeroFrom(xe.B, uint8(s)) {
					return a.Bin(EShr, w, xe.A, y)
				}
			}
			// Shr(Shl(v, s), s) -> v & mask(w-s)
			if xe.Op == EShl {
				if s1, ok := a.IsConst(xe.B); ok && s1 == s {
					return a.Bin(EAnd, w, xe.A, a.Const(w, MaskFor(w-uint8(s))))
				}
			}
		}

	case ESar:
		if ye.Op == EConst {
			s := ye.Imm & uint64(w-1)
			if w < 32 {
				s = ye.Imm & 31
			}
			if s == 0 {
				return x
			}
		}

	case ERol:
		if ye.Op == EConst {
			s := ye.Imm % uint64(w)
			if s == 0 {
				return x
			}
			if xe.Op == ERol {
				if s1, ok := a.IsConst(xe.B); ok {
					return a.Bin(ERol, w, xe.A, a.Const(w, (s1+s)%uint64(w)))
				}
			}
			if xe.Op == ERor {
				if s1, ok := a.IsConst(xe.B); ok {
					net := (s + uint64(w) - (s1 % uint64(w))) % uint64(w)
					return a.Bin(ERol, w, xe.A, a.Const(w, net))
				}
			}
			y = a.Const(w, s)
		}

	case ERor:
		if ye.Op == EConst {
			s := ye.Imm % uint64(w)
			if s == 0 {
				return x
			}
			if xe.Op == ERor {
				if s1, ok := a.IsConst(xe.B); ok {
					return a.Bin(ERor, w, xe.A, a.Const(w, (s1+s)%uint64(w)))
				}
			}
			if xe.Op == ERol {
				if s1, ok := a.IsConst(xe.B); ok {
					net := (s + uint64(w) - (s1 % uint64(w))) % uint64(w)
					return a.Bin(ERor, w, xe.A, a.Const(w, net))
				}
			}
			y = a.Const(w, s)
		}
	}

	return a.put(Expr{Op: op, Width: w, A: x, B: y})
}

// maskDisjoint returns true if (id & mask) is provably 0.
func (a *ExprArena) maskDisjoint(id ExprID, mask uint64) bool {
	if mask == 0 {
		return true
	}
	e := a.Get(id)
	switch e.Op {
	case EConst:
		return (e.Imm & mask) == 0
	case EAnd:
		if cv, ok := a.IsConst(e.B); ok && (cv&mask) == 0 {
			return true
		}
		return a.maskDisjoint(e.A, mask) || a.maskDisjoint(e.B, mask)
	case EZExt:
		srcMask := MaskFor(a.Get(e.A).Width)
		return (srcMask & mask) == 0
	case EShl:
		if sv, ok := a.IsConst(e.B); ok && sv < 64 {
			if ((^uint64(0) << sv) & mask) == 0 {
				return true
			}
		}
	}
	return false
}

// Rebuild re-interns an Expr through the simplifying constructors.
func (a *ExprArena) Rebuild(e Expr) ExprID {
	switch e.Op {
	case EInvalid:
		return ExprInvalid
	case EConst:
		return a.Const(e.Width, e.Imm)
	case ERegIn:
		return a.RegIn(e.Width, e.Aux)
	case EStackIn:
		return a.StackIn(e.Width, int64(e.Imm))
	case ECallRet:
		return a.CallRet(e.Width, uint32(e.Imm), e.Aux)
	case ELoad:
		return a.Load(e.Width, e.A, e.Aux)
	case ESelect:
		return a.Select(e.Width, e.A, e.B, e.C)
	case ECmp:
		return a.Cmp(e.Aux, e.Width, e.A, e.B)
	case ENot, ENeg, EZExt, ESExt, ETrunc:
		return a.Un(e.Op, e.Width, e.A)
	default:
		return a.Bin(e.Op, e.Width, e.A, e.B)
	}
}

// NodeCount returns the tree size of id (capped at 4096 to avoid blowing up on huge shared DAGs).
func (a *ExprArena) NodeCount(id ExprID) int {
	return a.nodeCountCap(id, 4096)
}

func (a *ExprArena) nodeCountCap(id ExprID, limit int) int {
	if id == ExprInvalid || limit <= 0 {
		return 0
	}
	e := a.Get(id)
	n := 1
	if e.A != ExprInvalid && n < limit {
		n += a.nodeCountCap(e.A, limit-n)
	}
	if e.B != ExprInvalid && n < limit {
		n += a.nodeCountCap(e.B, limit-n)
	}
	if e.C != ExprInvalid && n < limit {
		n += a.nodeCountCap(e.C, limit-n)
	}
	return n
}

func evalCmpCC(cc uint8, width uint8, a, b uint64) bool {
	m := MaskFor(width)
	a &= m
	b &= m
	diff := (a - b) & m
	signBit := uint64(1) << (width - 1)
	zf := diff == 0
	cf := a < b
	sf := (diff & signBit) != 0
	of := ((a ^ b) & (a ^ diff) & signBit) != 0
	pf := bits.OnesCount8(uint8(diff))%2 == 0

	switch cc & 0x0F {
	case 0: // O
		return of
	case 1: // NO
		return !of
	case 2: // B / C / NAE
		return cf
	case 3: // AE / NC / NB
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
		return sf != of
	case 13: // GE / NL
		return sf == of
	case 14: // LE / NG
		return zf || (sf != of)
	case 15: // G / NLE
		return !zf && (sf == of)
	default:
		return false
	}
}

// Eval evaluates id concretely using bindings in env (map[ExprID]uint64).
// Memoized across DAG nodes so shared subexpressions evaluate in linear time.
func (a *ExprArena) Eval(id ExprID, env map[ExprID]uint64) uint64 {
	v, _ := a.EvalWith(id, func(eid ExprID, _ Expr) (uint64, bool) {
		if env == nil {
			return 0, false
		}
		val, ok := env[eid]
		return val, ok
	})
	return v
}

// EvalWith evaluates id using a custom resolver callback for leaves or overridden atoms.
// Memoized across DAG nodes (both hit and miss) so deep diamond DAGs run in O(V) time!
func (a *ExprArena) EvalWith(id ExprID, resolve func(ExprID, Expr) (uint64, bool)) (uint64, bool) {
	type evalEntry struct {
		val uint64
		ok  bool
	}
	memo := make(map[ExprID]evalEntry, 64)
	var rec func(ExprID) (uint64, bool)
	rec = func(cur ExprID) (uint64, bool) {
		if cur == ExprInvalid {
			return 0, false
		}
		if ent, seen := memo[cur]; seen {
			return ent.val, ent.ok
		}
		e := a.Get(cur)
		m := MaskFor(e.Width)
		if resolve != nil {
			if v, ok := resolve(cur, e); ok {
				v &= m
				memo[cur] = evalEntry{val: v, ok: true}
				return v, true
			}
		}
		var res uint64
		fail := func() (uint64, bool) {
			memo[cur] = evalEntry{ok: false}
			return 0, false
		}
		switch e.Op {
		case EConst:
			res = e.Imm & m
		case ERegIn, EStackIn, ECallRet, ELoad:
			return fail()
		case ENot:
			av, ok := rec(e.A)
			if !ok {
				return fail()
			}
			res = (^av) & m
		case ENeg:
			av, ok := rec(e.A)
			if !ok {
				return fail()
			}
			res = (-av) & m
		case EZExt:
			av, ok := rec(e.A)
			if !ok {
				return fail()
			}
			res = (av & MaskFor(a.Get(e.A).Width)) & m
		case ESExt:
			av, ok := rec(e.A)
			if !ok {
				return fail()
			}
			res = SignExtend(av, a.Get(e.A).Width, e.Width)
		case ETrunc:
			av, ok := rec(e.A)
			if !ok {
				return fail()
			}
			res = av & m
		case EAdd:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 {
				return fail()
			}
			res = (av + bv) & m
		case ESub:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 {
				return fail()
			}
			res = (av - bv) & m
		case EMul, EIMul:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 {
				return fail()
			}
			res = (av * bv) & m
		case EUDiv:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 || (bv&m) == 0 {
				return fail()
			}
			res = ((av & m) / (bv & m)) & m
		case ESDiv:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 {
				return fail()
			}
			sy := int64(SignExtend(bv, e.Width, 64))
			if sy == 0 {
				return fail()
			}
			sx := int64(SignExtend(av, e.Width, 64))
			res = uint64(sx/sy) & m
		case EAnd:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 {
				return fail()
			}
			res = (av & bv) & m
		case EOr:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 {
				return fail()
			}
			res = (av | bv) & m
		case EXor:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 {
				return fail()
			}
			res = (av ^ bv) & m
		case EShl:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 {
				return fail()
			}
			s := uint(bv & uint64(e.Width-1))
			if e.Width < 32 {
				s = uint(bv & 31)
			}
			res = (av << s) & m
		case EShr:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 {
				return fail()
			}
			s := uint(bv & uint64(e.Width-1))
			if e.Width < 32 {
				s = uint(bv & 31)
			}
			res = ((av & m) >> s) & m
		case ESar:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 {
				return fail()
			}
			s := uint(bv & uint64(e.Width-1))
			if e.Width < 32 {
				s = uint(bv & 31)
			}
			sx := int64(SignExtend(av, e.Width, 64))
			res = uint64(sx>>s) & m
		case ERol:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 {
				return fail()
			}
			s := uint(bv) % uint(e.Width)
			av &= m
			res = ((av << s) | (av >> (uint(e.Width) - s))) & m
		case ERor:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 {
				return fail()
			}
			s := uint(bv) % uint(e.Width)
			av &= m
			res = ((av >> s) | (av << (uint(e.Width) - s))) & m
		case ECmp:
			av, ok1 := rec(e.A)
			bv, ok2 := rec(e.B)
			if !ok1 || !ok2 {
				return fail()
			}
			cmpW := a.Get(e.A).Width
			if cmpW == 0 {
				cmpW = e.Width
			}
			if evalCmpCC(e.Aux, cmpW, av, bv) {
				res = 1
			} else {
				res = 0
			}
		case ESelect:
			cv, ok1 := rec(e.A)
			if !ok1 {
				return fail()
			}
			if cv != 0 {
				tv, ok2 := rec(e.B)
				if !ok2 {
					return fail()
				}
				res = tv & m
			} else {
				fv, ok3 := rec(e.C)
				if !ok3 {
					return fail()
				}
				res = fv & m
			}
		default:
			return fail()
		}
		memo[cur] = evalEntry{val: res, ok: true}
		return res, true
	}
	return rec(id)
}

var ccNames = [16]string{
	"o", "no", "b", "ae", "e", "ne", "be", "a",
	"s", "ns", "p", "np", "l", "ge", "le", "g",
}

var segNames = [7]string{
	"", "es:", "cs:", "ss:", "ds:", "fs:", "gs:",
}

// Format renders id into a readable algebraic string.
// Caps total output size to avoid exponential blowup on pathological shared DAGs.
func (a *ExprArena) Format(id ExprID) string {
	var budget = 2048
	return a.formatDepth(id, 0, &budget)
}

func (a *ExprArena) formatDepth(id ExprID, depth int, budget *int) string {
	if id == ExprInvalid {
		return "<invalid>"
	}
	if depth > 32 || *budget <= 0 {
		return "..."
	}
	*budget--
	e := a.Get(id)
	switch e.Op {
	case EConst:
		if e.Imm < 10 {
			return fmt.Sprintf("%d", e.Imm)
		}
		return fmt.Sprintf("0x%x", e.Imm)
	case ERegIn:
		return RegName(e.Aux, e.Width)
	case EStackIn:
		off := int64(e.Imm)
		if off >= 0 {
			return fmt.Sprintf("stack[+0x%x]:i%d", off, e.Width)
		}
		return fmt.Sprintf("stack[-0x%x]:i%d", -off, e.Width)
	case ECallRet:
		return fmt.Sprintf("call#%d.%s", e.Imm, RegName(e.Aux, e.Width))
	case ENot:
		return fmt.Sprintf("~(%s)", a.formatDepth(e.A, depth+1, budget))
	case ENeg:
		return fmt.Sprintf("-(%s)", a.formatDepth(e.A, depth+1, budget))
	case EZExt:
		return fmt.Sprintf("zext%d(%s)", e.Width, a.formatDepth(e.A, depth+1, budget))
	case ESExt:
		return fmt.Sprintf("sext%d(%s)", e.Width, a.formatDepth(e.A, depth+1, budget))
	case ETrunc:
		return fmt.Sprintf("trunc%d(%s)", e.Width, a.formatDepth(e.A, depth+1, budget))
	case ELoad:
		seg := ""
		if int(e.Aux) < len(segNames) {
			seg = segNames[e.Aux]
		}
		return fmt.Sprintf("%s[%s]:i%d", seg, a.formatDepth(e.A, depth+1, budget), e.Width)
	case ECmp:
		cc := ccNames[e.Aux&0x0F]
		return fmt.Sprintf("(%s %s %s)", a.formatDepth(e.A, depth+1, budget), cc, a.formatDepth(e.B, depth+1, budget))
	case ESelect:
		return fmt.Sprintf("(%s ? %s : %s)", a.formatDepth(e.A, depth+1, budget), a.formatDepth(e.B, depth+1, budget), a.formatDepth(e.C, depth+1, budget))
	case EAdd:
		// Format x + (-small_const) cleanly as (x - small_const).
		if cv, ok := a.IsConst(e.B); ok {
			neg := (-cv) & MaskFor(e.Width)
			if neg > 0 && neg <= 0x100000 {
				if neg < 10 {
					return fmt.Sprintf("(%s - %d)", a.formatDepth(e.A, depth+1, budget), neg)
				}
				return fmt.Sprintf("(%s - 0x%x)", a.formatDepth(e.A, depth+1, budget), neg)
			}
		}
		return fmt.Sprintf("(%s + %s)", a.formatDepth(e.A, depth+1, budget), a.formatDepth(e.B, depth+1, budget))
	case ERol, ERor:
		return fmt.Sprintf("%s(%s, %s)", e.Op.String(), a.formatDepth(e.A, depth+1, budget), a.formatDepth(e.B, depth+1, budget))
	default:
		var sb strings.Builder
		sb.WriteByte('(')
		sb.WriteString(a.formatDepth(e.A, depth+1, budget))
		sb.WriteByte(' ')
		sb.WriteString(e.Op.String())
		sb.WriteByte(' ')
		sb.WriteString(a.formatDepth(e.B, depth+1, budget))
		sb.WriteByte(')')
		return sb.String()
	}
}
