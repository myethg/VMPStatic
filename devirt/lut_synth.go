package devirt

import (
	"sync"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/x86"
)

// SynthKind classifies the algebraic family recovered by SynthesizeLUTHandler.
type SynthKind uint8

const (
	SynthMobius  SynthKind = iota // Linear MBA polynomial over Z_{2^W}
	SynthBitMask                  // Single-bit predicate broadcast/select: (bit_p(in[0..k-1]) ? val1 : val0)
)

// SynthFormula stores the exact synthesized semantics of a VMP 3.12 nibble-LUT handler:
//   - SynthMobius: f(x_0, ..., x_{k-1}) = sum_{mask=0..2^k-1} Coeffs[mask] * AND_{i in mask}(x_i) (mod 2^Width)
//   - SynthBitMask: f(x_0, ..., x_{k-1}) = (((x_inIdx >> BitPos) & 1) != 0) ? Val1 : Val0
//     (covers VMP 3.12's flag-bit / MSB / ZF-bit predicate LUTs used in branchless conditional `vJmp`!)
type SynthFormula struct {
	Kind      SynthKind
	NumInputs int
	Coeffs    []int64
	Width     uint8
	InOffs    []int64 // VSP-relative input byte offsets observed at synthesis time
	// Fields for SynthBitMask:
	BitInput int    // index into inputs (0..k-1), or -1 if OR/AND of all k inputs
	BitJoin  uint8  // 0=single input, 1=OR of inputs (at bit BitPos), 2=AND of inputs (at bit BitPos)
	BitPos   uint8  // 0..Width-1 (commonly 63/31 for MSB, or 6 for ZF, 0 for CF, 7 for SF, 11 for OF)
	Val0     uint64 // output when tested bit == 0
	Val1     uint64 // output when tested bit == 1
}

type lutCacheKey struct {
	handlerPC uint64
	tableVA   uint64
	width     uint8
	numInputs int
	inOffHash uint64
	outOff    int64
}

// LUTCache is a goroutine-safe cache mapping (handlerPC, tableVA, width, numInputs)
// to its synthesized Möbius linear-MBA formula. Each unique LUT handler/table pair
// in a PE binary is synthesized once (~0.15ms) and replayed in O(1) on all later hits.
type LUTCache struct {
	mu      sync.RWMutex
	entries map[lutCacheKey]SynthFormula
	decMu   sync.Mutex
	decMap  map[*pe.Image]*x86.DecodeCache
}

// NewLUTCache allocates an empty thread-safe LUTCache.
func NewLUTCache() *LUTCache {
	return &LUTCache{
		entries: make(map[lutCacheKey]SynthFormula, 64),
		decMap:  make(map[*pe.Image]*x86.DecodeCache, 4),
	}
}

// DecodeCacheFor returns a shared x86.DecodeCache for img so concurrent workers
// decode VMP handler instructions at most once per image.
func (c *LUTCache) DecodeCacheFor(img *pe.Image) *x86.DecodeCache {
	if c == nil || img == nil {
		return x86.NewDecodeCache(img)
	}
	c.decMu.Lock()
	defer c.decMu.Unlock()
	if dc, ok := c.decMap[img]; ok {
		return dc
	}
	dc := x86.NewDecodeCache(img)
	c.decMap[img] = dc
	return dc
}

func hashInOffs(offs []int64) uint64 {
	h := uint64(14695981039346656037)
	for _, o := range offs {
		h ^= uint64(o)
		h *= 1099511628211
	}
	return h
}

// Lookup retrieves a previously synthesized formula for (handlerPC, tableVA, width, inOffs, outOff).
func (c *LUTCache) Lookup(handlerPC, tableVA uint64, width uint8, inOffs []int64, outOff int64) (SynthFormula, bool) {
	if c == nil {
		return SynthFormula{}, false
	}
	c.mu.RLock()
	f, ok := c.entries[lutCacheKey{
		handlerPC: handlerPC,
		tableVA:   tableVA,
		width:     width,
		numInputs: len(inOffs),
		inOffHash: hashInOffs(inOffs),
		outOff:    outOff,
	}]
	c.mu.RUnlock()
	return f, ok
}

// Store records a synthesized formula in the cache.
func (c *LUTCache) Store(handlerPC, tableVA uint64, outOff int64, f SynthFormula) {
	if c == nil {
		return
	}
	coeffsCopy := make([]int64, len(f.Coeffs))
	copy(coeffsCopy, f.Coeffs)
	offsCopy := make([]int64, len(f.InOffs))
	copy(offsCopy, f.InOffs)
	f.Coeffs = coeffsCopy
	f.InOffs = offsCopy

	c.mu.Lock()
	c.entries[lutCacheKey{
		handlerPC: handlerPC,
		tableVA:   tableVA,
		width:     f.Width,
		numInputs: f.NumInputs,
		inOffHash: hashInOffs(f.InOffs),
		outOff:    outOff,
	}] = f
	c.mu.Unlock()
}

// newLightCPU constructs a lightweight concrete x86.CPU sharing img.Mem (read-only)
// and an existing DecodeCache without triggering NewCPU's 2MB stack or DecodeCache allocation.
func newLightCPU(img *pe.Image, dec *x86.DecodeCache, stackBase uint64, stackMem []byte) *x86.CPU {
	c := &x86.CPU{
		Is64:      img.Is64,
		ImgBase:   img.ImageBase,
		ImgMem:    img.Mem,
		ImgRO:     true,
		StackBase: stackBase,
		StackMem:  stackMem,
		Flags:     0x202,
		Cache:     dec,
	}
	return c
}

// mobiusVerifyVecs are fixed high-entropy verification vectors used to reject
// non-linear-MBA functions (such as carry-less shifts, rotations, or non-bitwise
// table transforms) after solving the 2^k Boolean corner system.
var mobiusVerifyVecs = [3][4]uint64{
	{0x123456789abcdef0, 0x0fedcba987654321, 0x55aa55aa55aa55aa, 0x33cc33cc33cc33cc},
	{0xdeadbeefcafebabe, 0x1337133742424242, 0x8000000000000001, 0xfedcba9876543210},
	{0xaaaaaaaaaaaaaaaa, 0xcccccccccccccccc, 0xf0f0f0f0f0f0f0f0, 0x0f0f0f0f0f0f0f0f},
}

// FastMobiusTransform computes the exact linear-MBA coefficients c[0..2^k-1] from
// evaluations at the 2^k Boolean corners vals[mask] = f(bit0(mask), ..., bit_{k-1}(mask))
// in O(k * 2^k) time using Yates's algorithm.
func FastMobiusTransform(k int, vals []int64) []int64 {
	n := 1 << k
	c := make([]int64, n)
	copy(c, vals[:n])
	for bit := 0; bit < k; bit++ {
		stride := 1 << bit
		for mask := 0; mask < n; mask++ {
			if (mask & stride) != 0 {
				c[mask] -= c[mask^stride]
			}
		}
	}
	return c
}

// EvalMobiusFormula evaluates a linear-MBA formula with coefficients c on inputs
// modulo 2^width.
func EvalMobiusFormula(width uint8, inputs []uint64, coeffs []int64) uint64 {
	k := len(inputs)
	n := 1 << k
	if len(coeffs) < n {
		return 0
	}
	m := MaskFor(width)
	var acc uint64
	for mask := 0; mask < n; mask++ {
		if coeffs[mask] == 0 {
			continue
		}
		if mask == 0 {
			acc += uint64(coeffs[0])
			continue
		}
		term := m
		for i := 0; i < k; i++ {
			if (mask & (1 << i)) != 0 {
				term &= inputs[i]
			}
		}
		acc += uint64(coeffs[mask]) * term
	}
	return acc & m
}

// BuildSynthExpr converts any SynthFormula (linear-MBA Möbius OR bit-predicate broadcast)
// into a clean simplified ExprID inside arena.
func BuildSynthExpr(arena *ExprArena, formula SynthFormula, inputs []ExprID) ExprID {
	w := normalizeWidth(formula.Width)
	if formula.Kind == SynthBitMask {
		if formula.BitJoin == 3 || formula.BitJoin == 4 {
			target := MaskFor(w) &^ (uint64(1) << formula.BitPos)
			targetC := arena.Const(w, target)
			if formula.BitJoin == 4 {
				// AND of active inputs == target => Val0 else Val1.
				var acc ExprID
				for i := 0; i < len(inputs); i++ {
					if (formula.BitInput & (1 << i)) == 0 {
						continue
					}
					if acc == ExprInvalid {
						acc = inputs[i]
					} else {
						acc = arena.Bin(EAnd, w, acc, inputs[i])
					}
				}
				if acc == ExprInvalid {
					return arena.Const(w, formula.Val1)
				}
				condNe := arena.Cmp(x86.CC_NE, 8, acc, targetC)
				return arena.Select(w, condNe, arena.Const(w, formula.Val1), arena.Const(w, formula.Val0))
			}
			// BitJoin == 3: all active inputs == target => Val0 else Val1.
			var diff ExprID
			for i := 0; i < len(inputs); i++ {
				if (formula.BitInput & (1 << i)) == 0 {
					continue
				}
				d := arena.Bin(EXor, w, inputs[i], targetC)
				if diff == ExprInvalid {
					diff = d
				} else {
					diff = arena.Bin(EOr, w, diff, d)
				}
			}
			if diff == ExprInvalid {
				return arena.Const(w, formula.Val1)
			}
			condNe := arena.Cmp(x86.CC_NE, 8, diff, arena.Const(w, 0))
			return arena.Select(w, condNe, arena.Const(w, formula.Val1), arena.Const(w, formula.Val0))
		}

		var testExpr ExprID
		if formula.BitJoin == 0 && formula.BitInput >= 0 && formula.BitInput < len(inputs) {
			testExpr = inputs[formula.BitInput]
		} else if len(inputs) > 0 {
			testExpr = inputs[0]
			for i := 1; i < len(inputs); i++ {
				if formula.BitJoin == 1 {
					testExpr = arena.Bin(EOr, w, testExpr, inputs[i])
				} else {
					testExpr = arena.Bin(EAnd, w, testExpr, inputs[i])
				}
			}
		} else {
			return arena.Const(w, formula.Val0)
		}

		// Express ((testExpr >> BitPos) & 1) != 0 as a clean ECmp!
		var cond ExprID
		bitMask := uint64(1) << formula.BitPos
		if formula.BitPos == w-1 {
			// MSB == 1  <=>  signed testExpr < 0!
			cond = arena.Cmp(x86.CC_L, 8, testExpr, arena.Const(w, 0))
		} else {
			masked := arena.Bin(EAnd, w, testExpr, arena.Const(w, bitMask))
			cond = arena.Cmp(x86.CC_NE, 8, masked, arena.Const(w, 0))
		}
		return arena.Select(w, cond, arena.Const(w, formula.Val1), arena.Const(w, formula.Val0))
	}
	return BuildMobiusExpr(arena, w, inputs, formula.Coeffs)
}

// BuildMobiusExpr converts solved linear-MBA Möbius coefficients into a clean,
// simplified ExprID inside arena, recognizing canonical 1- and 2-input bitwise
// and arithmetic identities directly.
func BuildMobiusExpr(arena *ExprArena, width uint8, inputs []ExprID, coeffs []int64) ExprID {
	w := normalizeWidth(width)
	m := MaskFor(w)
	k := len(inputs)
	n := 1 << k
	if k == 0 || len(coeffs) < n {
		if len(coeffs) > 0 {
			return arena.Const(w, uint64(coeffs[0])&m)
		}
		return arena.Const(w, 0)
	}

	// Fast canonical recognizers for common 1-input and 2-input ALU ops.
	if k == 1 {
		c0, c1 := coeffs[0], coeffs[1]
		switch {
		case c0 == 0 && c1 == 0:
			return arena.Const(w, 0)
		case c0 == 0 && c1 == 1:
			return inputs[0]
		case c0 == 0 && c1 == -1:
			return arena.Un(ENeg, w, inputs[0])
		case c0 == -1 && c1 == -1:
			// -1 - x == ~x
			return arena.Un(ENot, w, inputs[0])
		case c0 == -1 && c1 == 1:
			// x - 1
			return arena.Bin(ESub, w, inputs[0], arena.Const(w, 1))
		case c1 == 1:
			return arena.Bin(EAdd, w, inputs[0], arena.Const(w, uint64(c0)&m))
		case c1 == -1:
			return arena.Bin(ESub, w, arena.Const(w, uint64(c0)&m), inputs[0])
		}
	}

	if k == 2 {
		c0, c1, c2, c3 := coeffs[0], coeffs[1], coeffs[2], coeffs[3]
		a, b := inputs[0], inputs[1]
		switch {
		case c0 == 0 && c1 == 1 && c2 == 1 && c3 == 0:
			return arena.Bin(EAdd, w, a, b)
		case c0 == 0 && c1 == 1 && c2 == -1 && c3 == 0:
			return arena.Bin(ESub, w, a, b)
		case c0 == 0 && c1 == -1 && c2 == 1 && c3 == 0:
			return arena.Bin(ESub, w, b, a)
		case c0 == 0 && c1 == 1 && c2 == 1 && c3 == -2:
			return arena.Bin(EXor, w, a, b)
		case c0 == 0 && c1 == 1 && c2 == 1 && c3 == -1:
			return arena.Bin(EOr, w, a, b)
		case c0 == 0 && c1 == 0 && c2 == 0 && c3 == 1:
			return arena.Bin(EAnd, w, a, b)
		case c0 == -1 && c1 == 0 && c2 == 0 && c3 == -1:
			// ~(a & b) = NAND
			return arena.Un(ENot, w, arena.Bin(EAnd, w, a, b))
		case c0 == -1 && c1 == -1 && c2 == -1 && c3 == 1:
			// ~(a | b) = NOR
			return arena.Un(ENot, w, arena.Bin(EOr, w, a, b))
		case c0 == -1 && c1 == -1 && c2 == -1 && c3 == 2:
			// ~(a ^ b) = XNOR
			return arena.Un(ENot, w, arena.Bin(EXor, w, a, b))
		case c0 == 0 && c1 == 1 && c2 == 0 && c3 == -1:
			// a & ~b
			return arena.Bin(EAnd, w, a, arena.Un(ENot, w, b))
		case c0 == 0 && c1 == 0 && c2 == 1 && c3 == -1:
			// ~a & b
			return arena.Bin(EAnd, w, arena.Un(ENot, w, a), b)
		case c0 == -1 && c1 == -1 && c2 == 0 && c3 == 1:
			// ~a | b
			return arena.Bin(EOr, w, arena.Un(ENot, w, a), b)
		case c0 == -1 && c1 == 0 && c2 == -1 && c3 == 1:
			// a | ~b
			return arena.Bin(EOr, w, a, arena.Un(ENot, w, b))
		case c1 == 1 && c2 == 1 && c3 == 0:
			return arena.Bin(EAdd, w, arena.Bin(EAdd, w, a, b), arena.Const(w, uint64(c0)&m))
		case c1 == 1 && c2 == 1 && c3 == -2:
			return arena.Bin(EAdd, w, arena.Bin(EXor, w, a, b), arena.Const(w, uint64(c0)&m))
		case c1 == 1 && c2 == 1 && c3 == -1:
			return arena.Bin(EAdd, w, arena.Bin(EOr, w, a, b), arena.Const(w, uint64(c0)&m))
		}
	}

	// General linear-MBA polynomial builder over Z_{2^w}.
	// First check if removing a constant c0 leaves a clean canonical 2-input pattern.
	acc := ExprInvalid
	addTerm := func(term ExprID) {
		if acc == ExprInvalid {
			acc = term
		} else {
			acc = arena.Bin(EAdd, w, acc, term)
		}
	}
	subTerm := func(term ExprID) {
		if acc == ExprInvalid {
			acc = arena.Un(ENeg, w, term)
		} else {
			acc = arena.Bin(ESub, w, acc, term)
		}
	}

	// Emit positive terms first, then negative terms, then constant term.
	for _, wantNeg := range []bool{false, true} {
		for mask := 1; mask < n; mask++ {
			coef := coeffs[mask]
			if coef == 0 || (coef < 0) != wantNeg {
				continue
			}
			mon := ExprInvalid
			for i := 0; i < k; i++ {
				if (mask & (1 << i)) != 0 {
					if mon == ExprInvalid {
						mon = inputs[i]
					} else {
						mon = arena.Bin(EAnd, w, mon, inputs[i])
					}
				}
			}
			switch coef {
			case 1:
				addTerm(mon)
			case -1:
				subTerm(mon)
			case 2:
				addTerm(arena.Bin(EShl, w, mon, arena.Const(w, 1)))
			case -2:
				subTerm(arena.Bin(EShl, w, mon, arena.Const(w, 1)))
			case 4:
				addTerm(arena.Bin(EShl, w, mon, arena.Const(w, 2)))
			case -4:
				subTerm(arena.Bin(EShl, w, mon, arena.Const(w, 2)))
			default:
				if coef > 0 {
					addTerm(arena.Bin(EMul, w, mon, arena.Const(w, uint64(coef)&m)))
				} else {
					subTerm(arena.Bin(EMul, w, mon, arena.Const(w, uint64(-coef)&m)))
				}
			}
		}
	}

	if coeffs[0] != 0 {
		c0 := coeffs[0]
		if c0 > 0 {
			addTerm(arena.Const(w, uint64(c0)&m))
		} else if acc != ExprInvalid {
			subTerm(arena.Const(w, uint64(-c0)&m))
		} else {
			acc = arena.Const(w, uint64(c0)&m)
		}
	}

	if acc == ExprInvalid {
		return arena.Const(w, 0)
	}
	return acc
}

// EvalLUTHandlerTwoPoint executes an isolated LUT handler concretely at two input
// assignments (trueVals and falseVals) for inputs that are all ESelect(cond, cT, cF)
// over a shared condition, returning (outWhenTrue, outWhenFalse, true) in O(1) time.
func EvalLUTHandlerTwoPoint(
	img *pe.Image,
	cache *LUTCache,
	startPC, endPC uint64,
	initRegs [16]uint64,
	initFlags uint64,
	stackBase uint64,
	stackMem []byte,
	extraMem map[uint64]byte,
	vspBase uint64,
	inOffs []int64,
	trueVals, falseVals []uint64,
	outAddr uint64,
	width uint8,
) (uint64, uint64, bool) {
	if len(inOffs) == 0 || len(trueVals) != len(inOffs) || len(falseVals) != len(inOffs) {
		return 0, 0, false
	}
	w := normalizeWidth(width)
	byteSz := w / 8
	workStack := make([]byte, len(stackMem))
	cpu := newLightCPU(img, cache.DecodeCacheFor(img), stackBase, workStack)

	var overlay map[uint64]byte
	if len(extraMem) > 0 {
		overlay = make(map[uint64]byte, len(extraMem)+32)
		cpu.OnMemRead = func(c *x86.CPU, addr uint64, sz uint8) (uint64, bool) {
			if addr >= c.StackBase && addr+uint64(sz) <= c.StackBase+uint64(len(c.StackMem)) {
				return 0, false
			}
			var v uint64
			found := false
			for i := uint8(0); i < sz; i++ {
				if b, ok := overlay[addr+uint64(i)]; ok {
					v |= uint64(b) << (8 * i)
					found = true
				} else if b, ok := img.ReadU8(addr + uint64(i)); ok {
					v |= uint64(b) << (8 * i)
				}
			}
			return v, found
		}
		cpu.OnMemWrite = func(c *x86.CPU, addr uint64, sz uint8, val uint64) {
			if addr >= c.StackBase && addr+uint64(sz) <= c.StackBase+uint64(len(c.StackMem)) {
				return
			}
			for i := uint8(0); i < sz; i++ {
				overlay[addr+uint64(i)] = byte(val >> (8 * i))
			}
		}
	}

	evalOne := func(vals []uint64) (uint64, bool) {
		cpu.Regs = initRegs
		cpu.Flags = initFlags
		cpu.RIP = startPC
		cpu.Steps = 0
		copy(workStack, stackMem)
		if overlay != nil {
			clear(overlay)
			for a, b := range extraMem {
				overlay[a] = b
			}
		}
		for i, off := range inOffs {
			addr := uint64(int64(vspBase) + off)
			cpu.WriteMem(addr, byteSz, vals[i])
		}
		for st := 0; st < 25000 && cpu.RIP != endPC; st++ {
			if _, err := cpu.Step(); err != nil {
				return 0, false
			}
		}
		if cpu.RIP != endPC {
			return 0, false
		}
		out, ok := cpu.ReadMem(outAddr, byteSz)
		if !ok {
			return 0, false
		}
		return out & MaskFor(w), true
	}

	outT, ok1 := evalOne(trueVals)
	if !ok1 {
		return 0, 0, false
	}
	outF, ok2 := evalOne(falseVals)
	if !ok2 {
		return 0, 0, false
	}
	return outT, outF, true
}

// SynthesizeLUTHandler runs a black-box O(1) Fast Möbius Transform synthesis of a
// single VMP 3.12 nibble-table LUT handler executing concretely from startPC to endPC
// via x86.CPU.
//
// Parameters:
//   - img: read-only PE image (shared across workers, never mutated here)
//   - cache: optional shared LUTCache (checked before running probes; populated on success)
//   - startPC, endPC: handler entry VA and next-handler entry VA
//   - tableVA: LUT base address inside the image (0 if unknown; used as part of cache key)
//   - initRegs, initFlags: architectural CPU state at startPC
//   - stackBase, stackMem: snapshot of the handler's concrete stack slice at startPC
//   - extraMem: optional extra concrete writes outside stack/image at startPC
//   - vspBase: concrete VSP address at startPC
//   - inOffs: VSP-relative byte offsets of the 1..4 symbolic input operands
//   - outAddr: concrete address of the handler's output slot at endPC
//   - width: operand bit-width (8, 16, 32, or 64)
func SynthesizeLUTHandler(
	img *pe.Image,
	cache *LUTCache,
	startPC, endPC, tableVA uint64,
	initRegs [16]uint64,
	initFlags uint64,
	stackBase uint64,
	stackMem []byte,
	extraMem map[uint64]byte,
	vspBase uint64,
	inOffs []int64,
	outAddr uint64,
	width uint8,
) (SynthFormula, bool) {
	k := len(inOffs)
	if k < 1 || k > 4 {
		return SynthFormula{}, false
	}
	w := normalizeWidth(width)
	byteSz := w / 8
	outOff := int64(outAddr) - int64(vspBase)

	// Fast cache hit: O(1) lookup, zero emulation!
	if cache != nil && tableVA != 0 {
		if f, ok := cache.Lookup(startPC, tableVA, w, inOffs, outOff); ok {
			return f, true
		}
	}

	// Build a single lightweight reusable concrete x86.CPU (zero NewCPU DecodeCache/2MB stack bloat!).
	workStack := make([]byte, len(stackMem))
	cpu := newLightCPU(img, cache.DecodeCacheFor(img), stackBase, workStack)

	// Extra writable overlay for rare writes outside stack (e.g. .data / heap buffer).
	var overlay map[uint64]byte
	if len(extraMem) > 0 {
		overlay = make(map[uint64]byte, len(extraMem)+32)
		cpu.OnMemRead = func(c *x86.CPU, addr uint64, sz uint8) (uint64, bool) {
			if addr >= c.StackBase && addr+uint64(sz) <= c.StackBase+uint64(len(c.StackMem)) {
				return 0, false
			}
			var v uint64
			found := false
			for i := uint8(0); i < sz; i++ {
				if b, ok := overlay[addr+uint64(i)]; ok {
					v |= uint64(b) << (8 * i)
					found = true
				} else if b, ok := img.ReadU8(addr + uint64(i)); ok {
					v |= uint64(b) << (8 * i)
				}
			}
			if found {
				return v, true
			}
			return 0, false
		}
		cpu.OnMemWrite = func(c *x86.CPU, addr uint64, sz uint8, val uint64) {
			if addr >= c.StackBase && addr+uint64(sz) <= c.StackBase+uint64(len(c.StackMem)) {
				return
			}
			for i := uint8(0); i < sz; i++ {
				overlay[addr+uint64(i)] = byte(val >> (8 * i))
			}
		}
	}

	evalConc := func(inputs []uint64) (uint64, bool) {
		cpu.Regs = initRegs
		cpu.Flags = initFlags
		cpu.RIP = startPC
		cpu.Steps = 0
		copy(workStack, stackMem)
		if overlay != nil {
			clear(overlay)
			for a, b := range extraMem {
				overlay[a] = b
			}
		}
		for i, off := range inOffs {
			addr := uint64(int64(vspBase) + off)
			cpu.WriteMem(addr, byteSz, inputs[i])
		}

		// Execute until endPC (a LUT handler runs ~800..4000 instructions; cap at 25,000).
		for st := 0; st < 25000 && cpu.RIP != endPC; st++ {
			if _, err := cpu.Step(); err != nil {
				return 0, false
			}
		}
		if cpu.RIP != endPC {
			return 0, false
		}
		out, ok := cpu.ReadMem(outAddr, byteSz)
		if !ok {
			return 0, false
		}
		return out & MaskFor(w), true
	}

	n := 1 << k
	vals := make([]int64, n)
	inBuf := make([]uint64, k)
	for mask := 0; mask < n; mask++ {
		for i := 0; i < k; i++ {
			if (mask & (1 << i)) != 0 {
				inBuf[i] = 1
			} else {
				inBuf[i] = 0
			}
		}
		out, ok := evalConc(inBuf)
		if !ok {
			return SynthFormula{}, false
		}
		// Sign-extend small results so -1 (0xFFFF...FF) becomes int64(-1) regardless of width!
		vals[mask] = int64(SignExtend(out, w, 64))
	}

	coeffs := FastMobiusTransform(k, vals)

	// Verify solved linear-MBA formula against 3 high-entropy random vectors.
	m := MaskFor(w)
	mobiusOK := true
	for _, rv := range mobiusVerifyVecs {
		for i := 0; i < k; i++ {
			inBuf[i] = rv[i] & m
		}
		got, ok := evalConc(inBuf)
		if !ok {
			mobiusOK = false
			break
		}
		want := EvalMobiusFormula(w, inBuf, coeffs)
		if got != want {
			mobiusOK = false
			break
		}
	}

	if mobiusOK {
		formula := SynthFormula{
			Kind:      SynthMobius,
			NumInputs: k,
			Coeffs:    coeffs,
			Width:     w,
			InOffs:    append([]int64(nil), inOffs...),
		}
		if cache != nil && tableVA != 0 {
			cache.Store(startPC, tableVA, outOff, formula)
		}
		return formula, true
	}

	// Fallback synthesizer: Single-Bit Predicate Broadcast LUT (used by VMP 3.12 C>=20 for
	// branchless conditional `vJmp` flag extraction — e.g. MSB check `bit63(x) ? -1 : 0x7fff...`,
	// ZF/CF/SF/OF bit-6/bit-0/bit-7/bit-11 broadcast `(bit6(a|b) ? -1 : ~0x40)` or
	// `(bit6(a&b) ? -1 : 0)`!).
	// Probe candidate bit positions (MSB, 0, 2, 6, 7, 11, then remaining bits if needed) in ~1ms!
	if bf, ok := synthesizeBitMaskLUT(k, w, inOffs, evalConc); ok {
		if cache != nil && tableVA != 0 {
			cache.Store(startPC, tableVA, outOff, bf)
		}
		return bf, true
	}

	return SynthFormula{}, false
}

// synthesizeBitMaskLUT detects single-bit predicate / flag-broadcast LUT handlers of the form:
//
//	f(x_0, ..., x_{k-1}) = (bit_p(join(x)) != 0) ? Val1 : Val0
//
// where join is either a single input x_i, OR(x_0..x_{k-1}), or AND(x_0..x_{k-1}).
// Verified against 6 high-entropy random vectors covering both bit=0 and bit=1!
func synthesizeBitMaskLUT(k int, w uint8, inOffs []int64, evalConc func([]uint64) (uint64, bool)) (SynthFormula, bool) {
	m := MaskFor(w)
	inBuf := make([]uint64, k)

	// Evaluate at all-0 and all-1 first.
	for i := 0; i < k; i++ {
		inBuf[i] = 0
	}
	vZero, ok := evalConc(inBuf)
	if !ok {
		return SynthFormula{}, false
	}
	for i := 0; i < k; i++ {
		inBuf[i] = m
	}
	vAll1, ok := evalConc(inBuf)
	if !ok {
		return SynthFormula{}, false
	}

	// Prioritize the most common VMP flag/sign bit positions first!
	prioBits := []uint8{w - 1, 6, 0, 7, 11, 2, 4}
	seenBit := make(map[uint8]bool, len(prioBits))
	candBits := make([]uint8, 0, w)
	for _, b := range prioBits {
		if b < w && !seenBit[b] {
			seenBit[b] = true
			candBits = append(candBits, b)
		}
	}
	for b := uint8(0); b < w; b++ {
		if !seenBit[b] {
			candBits = append(candBits, b)
		}
	}

	// Find which bit position p toggles the output cleanly!
	// Handles BOTH direct bit-broadcast (`vZero != vAll1`: setting bit p flips vZero->vAll1)
	// AND negated bit-broadcast like H#52 (`~0x40 -> 0, else -1`: clearing bit p from all-1
	// yields a distinct value vClear != vAll1, whereas all other bits don't matter)!
	hitBit := int(-1)
	val0 := vZero
	val1 := vAll1
	for _, p := range candBits {
		bitVal := uint64(1) << p
		for i := 0; i < k; i++ {
			inBuf[i] = bitVal
		}
		vSet, ok := evalConc(inBuf)
		if !ok {
			return SynthFormula{}, false
		}
		for i := 0; i < k; i++ {
			inBuf[i] = m &^ bitVal
		}
		vClr, ok := evalConc(inBuf)
		if !ok {
			return SynthFormula{}, false
		}
		if vSet == vAll1 && vClr == vZero && vSet != vClr {
			hitBit = int(p)
			val0 = vClr
			val1 = vSet
			break
		}
		// Exact-constant / inverted bit check (e.g. H#52: output is vClr when all inputs == m &^ bitVal,
		// else vAll1; note vZero == vAll1 in that case because 0 != m &^ bitVal!):
		if vClr != vAll1 && vSet == vAll1 {
			hitBit = int(p)
			val0 = vClr
			val1 = vAll1
			break
		}
		if vSet != vZero && vClr == vZero {
			hitBit = int(p)
			val0 = vZero
			val1 = vSet
			break
		}
	}
	if hitBit < 0 {
		return SynthFormula{}, false
	}
	p := uint8(hitBit)
	bitVal := uint64(1) << p

	// Fast check FIRST when vZero == vAll1 (like H#52 where ONLY `m &^ bitVal` produces `val0`!):
	// Skip the bit-predicate branch and test exact-constant equality directly!
	if vZero == vAll1 {
		target := m &^ bitVal
		eqOK := true
		for _, rv := range mobiusVerifyVecs {
			for i := 0; i < k; i++ {
				inBuf[i] = rv[i] & m
				if inBuf[i] == target {
					inBuf[i] ^= 1
				}
			}
			got, ok := evalConc(inBuf)
			if !ok || got != val1 {
				eqOK = false
				break
			}
		}
		if eqOK {
			activeMask := uint8(0)
			for i := 0; i < k; i++ {
				for j := 0; j < k; j++ {
					inBuf[j] = target
				}
				inBuf[i] = m
				if got, ok := evalConc(inBuf); ok && got == val1 {
					activeMask |= 1 << i
				}
			}
			// If changing a single input didn't flip val0 -> val1, then ALL inputs together
			// are OR/AND-combined (like `f(a,b) = ((a|b) == target) ? val0 : val1` or `((a&b) == target)`!):
			// test whether `(a & b) == target` (when setting one to m leaves a&b == target, so changing one
			// to 0 flips it!) vs `(a | b) == target` (setting one to m flips it, already handled above!).
			if activeMask == 0 {
				for i := 0; i < k; i++ {
					for j := 0; j < k; j++ {
						inBuf[j] = target
					}
					inBuf[i] = 0
					if got, ok := evalConc(inBuf); ok && got == val1 {
						activeMask |= 1 << i
					}
				}
				if activeMask != 0 {
					return SynthFormula{
						Kind:      SynthBitMask,
						NumInputs: k,
						Width:     w,
						InOffs:    append([]int64(nil), inOffs...),
						BitInput:  int(activeMask),
						BitJoin:   4, // AND of active inputs == target => Val0 else Val1
						BitPos:    p,
						Val0:      val0,
						Val1:      val1,
					}, true
				}
			}
			if activeMask != 0 {
				return SynthFormula{
					Kind:      SynthBitMask,
					NumInputs: k,
					Width:     w,
					InOffs:    append([]int64(nil), inOffs...),
					BitInput:  int(activeMask),
					BitJoin:   3,
					BitPos:    p,
					Val0:      val0,
					Val1:      val1,
				}, true
			}
		}
		return SynthFormula{}, false
	}

	// Determine whether the bit test uses a single input, OR of all inputs, or AND of all inputs.
	// Note: for multi-input handlers where one input is unrelated (e.g. H#52 `inOffs=[0, 8, 12]` where
	// `12` is an overlapping/uninvolved slot), identify the active subset (single, OR of active, AND of active)!
	bitInput := 0
	bitJoin := uint8(0) // 0=single, 1=OR, 2=AND
	if k > 1 {
		// Test flipping bit p on each individual input while others have bit p = 0 (at base = all-other-bits 0 or 1).
		// Check both from base0=0 (detects OR / single) and base1=m (detects AND / single).
		var orHits, andHits []int
		for i := 0; i < k; i++ {
			for j := 0; j < k; j++ {
				inBuf[j] = 0
			}
			inBuf[i] = bitVal
			if v, ok := evalConc(inBuf); ok && v == val1 {
				orHits = append(orHits, i)
			}
			for j := 0; j < k; j++ {
				inBuf[j] = m
			}
			inBuf[i] = m &^ bitVal
			if v, ok := evalConc(inBuf); ok && v == val0 {
				andHits = append(andHits, i)
			}
		}
		if len(orHits) == 1 {
			bitInput = orHits[0]
			bitJoin = 0
		} else if len(andHits) == 1 {
			bitInput = andHits[0]
			bitJoin = 0
		} else if len(orHits) == k {
			bitInput = -1
			bitJoin = 1 // OR
		} else if len(andHits) == k {
			bitInput = -1
			bitJoin = 2 // AND
		} else if len(orHits) > 1 {
			// Active subset OR: use bitInput = first active if all others are irrelevant? No, check OR of all!
			bitInput = -1
			bitJoin = 1
		} else if len(andHits) > 1 {
			bitInput = -1
			bitJoin = 2
		} else {
			// Check if toggling bit p on ALL inputs at base = m &^ bitVal vs m works (pure AND of 2 active inputs)
			// or fall back to testing single inputs at base = m &^ bitVal.
			for i := 0; i < k; i++ {
				for j := 0; j < k; j++ {
					inBuf[j] = m &^ bitVal
				}
				inBuf[i] = m
				if v, ok := evalConc(inBuf); ok && v == val1 {
					orHits = append(orHits, i)
				}
			}
			if len(orHits) == 1 {
				bitInput = orHits[0]
				bitJoin = 0
			} else if len(orHits) >= 2 {
				bitInput = -1
				bitJoin = 1
			} else {
				return SynthFormula{}, false
			}
		}
	}

	// Verify on 6 randomized vectors (3 with tested bit forced 0, 3 with tested bit forced 1)!
	evalBitPred := func(xs []uint64) uint64 {
		var test uint64
		switch bitJoin {
		case 0:
			test = xs[bitInput]
		case 1:
			for _, x := range xs {
				test |= x
			}
		case 2:
			test = m
			for _, x := range xs {
				test &= x
			}
		}
		if (test & bitVal) != 0 {
			return val1
		}
		return val0
	}

	// First check if a simple single-bit predicate matches 6 random vectors.
	verified := true
	for _, rv := range mobiusVerifyVecs {
		for i := 0; i < k; i++ {
			inBuf[i] = (rv[i] & m) &^ bitVal
		}
		got, ok := evalConc(inBuf)
		if !ok || got != evalBitPred(inBuf) {
			verified = false
			break
		}
		for i := 0; i < k; i++ {
			inBuf[i] = (rv[i] & m) | bitVal
		}
		got, ok = evalConc(inBuf)
		if !ok || got != evalBitPred(inBuf) {
			verified = false
			break
		}
	}
	if verified {
		return SynthFormula{
			Kind:      SynthBitMask,
			NumInputs: k,
			Width:     w,
			InOffs:    append([]int64(nil), inOffs...),
			BitInput:  bitInput,
			BitJoin:   bitJoin,
			BitPos:    p,
			Val0:      val0,
			Val1:      val1,
		}, true
	}

	// Second check: Exact-Constant Equality Predicate!
	// Handles H#52 (`f(a, b) = (a == ~0x40 && b == ~0x40) ? 0 : -1`, i.e., `~(a | b) == 0x40 ? 0 : -1`,
	// which is literally `f(x) = (x == targetConst) ? val0 : val1`!).
	// Since `vClr != vAll1` at `target = m &^ bitVal`, test whether `f(x) == val0` iff `x == target`!
	if vClrAll, ok := func() (uint64, bool) {
		for i := 0; i < k; i++ {
			inBuf[i] = m &^ bitVal
		}
		return evalConc(inBuf)
	}(); ok && vClrAll == val0 && val0 != val1 {
		// Verify that clearing ANY OTHER bit ALSO gives val1 (confirming exact equality to `m &^ bitVal`!)
		target := m &^ bitVal
		eqOK := true
		for _, rv := range mobiusVerifyVecs {
			for i := 0; i < k; i++ {
				inBuf[i] = rv[i] & m
				if inBuf[i] == target {
					inBuf[i] ^= 1
				}
			}
			got, ok := evalConc(inBuf)
			if !ok || got != val1 {
				eqOK = false
				break
			}
		}
		if eqOK {
			// Encode as SynthBitMask with BitJoin = 3 (exact equality to Val0-target = m &^ (1<<p) across active inputs).
			// Find which inputs actually matter (changing input i from target to m flips val0 -> val1).
			activeMask := uint8(0)
			for i := 0; i < k; i++ {
				for j := 0; j < k; j++ {
					inBuf[j] = target
				}
				inBuf[i] = m
				if got, ok := evalConc(inBuf); ok && got == val1 {
					activeMask |= 1 << i
				}
			}
			if activeMask != 0 {
				return SynthFormula{
					Kind:      SynthBitMask,
					NumInputs: k,
					Width:     w,
					InOffs:    append([]int64(nil), inOffs...),
					BitInput:  int(activeMask),
					BitJoin:   3, // exact equality of all inputs in activeMask to `m &^ (1<<BitPos)` => Val0 else Val1
					BitPos:    p,
					Val0:      val0,
					Val1:      val1,
				}, true
			}
		}
	}

	return SynthFormula{}, false
}
