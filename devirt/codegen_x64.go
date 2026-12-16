package devirt

import (
	"encoding/binary"
	"fmt"

	"github.com/notsnakesilent/VMPStatic/x86"
)

// CompileX64 compiles a complete, optimized x86-64 IRFunc into position-aware
// native x86-64 machine code placed at baseVA.
//
// Calling-convention neutrality:
//   - No ABI assumptions are hardcoded: every register modified in OutRegs is
//     written, every callee-saved or live register used internally as scratch is
//     saved/restored, and the original function-entry RSP is preserved in a
//     frame register so EStackIn(off) always resolves to [entry_rsp + off] and
//     ECallRet / StmtCall execute with 16-byte stack alignment + 32-byte Win64
//     shadow space when calls occur.
//   - Fast path: when a function is a pure single-block return with no calls,
//     no memory stores, no block-entry register hazards, and no callee-saved
//     clobbers, we emit compact zero-frame native code (no prologue/epilogue).
func CompileX64(fn *IRFunc, baseVA uint64) ([]byte, error) {
	if fn == nil || !fn.Is64 {
		return nil, fmt.Errorf("CompileX64: invalid x64 IRFunc")
	}
	if len(fn.Blocks) == 0 {
		return nil, fmt.Errorf("CompileX64: empty CFG")
	}
	if fn.Arena == nil {
		return nil, fmt.Errorf("CompileX64: nil ExprArena")
	}
	cg := &x64Gen{
		fn:        fn,
		arena:     fn.Arena,
		baseVA:    baseVA,
		blockOffs: make([]int, len(fn.Blocks)),
	}
	for i := range cg.blockOffs {
		cg.blockOffs[i] = -1
	}
	return cg.compile()
}

type rel32Fixup struct {
	patchOff int // offset of 4-byte disp32 in buf
	nextOff  int // offset of next instruction (RIP base for rel32)
	targetBB int // destination basic block index
}

type x64Gen struct {
	fn        *IRFunc
	arena     *ExprArena
	baseVA    uint64
	buf       []byte
	blockOffs []int
	fixups    []rel32Fixup

	// Frame layout when using frame mode (uses RBP as saved frame anchor):
	//   [rbp + 0]         = saved caller RBP
	//   [rbp + 8]         = return address (= entry RSP + 0)
	//   [rbp + 8 + off]   = entry_RSP + off  (so EStackIn(off) is [rbp + 8 + off])
	//   [rbp - 8*(i+1)]   = saved live/callee-saved regs (if any)
	//   [rbp - regSnapBase - 8*r] = block-entry architectural register snapshot r (0..15)
	//   [rbp - slotBase - 8*s]    = virtual temp slot s
	//   [rbp - callBase - 8*(c*16+r)] = saved post-call registers for ECallRet
	useFrame     bool
	frameSize    int32 // bytes subtracted from RSP after push rbp; mov rbp, rsp
	regSnapOff   int32 // positive distance below RBP where reg 0 sits: [rbp - regSnapOff - 8*r]
	tmpRegOff    int32 // staging area for parallel OutRegs: [rbp - tmpRegOff - 8*r]
	slotBaseOff  int32 // [rbp - slotBaseOff - 8*slot]
	callBaseOff  int32 // [rbp - callBaseOff - 8*(callIdx*16+r)]
	maxSlots     int32
	maxCalls     int32
	hasCalls     bool
	entrySnapReg uint16 // bitmask of regs whose block-entry snapshot is referenced
	liveOutMask  uint16 // bitmask of regs written by any OutRegs
	exprDepth    int    // recursion guard for deep DAGs
}

const (
	maxEmitCodeBytes = 512 * 1024 // safety cap against exponential DAG code blowup
	maxEmitDepth     = 96
)

func (g *x64Gen) emit(bs ...byte) { g.buf = append(g.buf, bs...) }

func (g *x64Gen) emitU16(v uint16) {
	var b [2]byte
	binary.LittleEndian.PutUint16(b[:], v)
	g.buf = append(g.buf, b[:]...)
}

func (g *x64Gen) emitU32(v uint32) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	g.buf = append(g.buf, b[:]...)
}

func (g *x64Gen) emitU64(v uint64) {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], v)
	g.buf = append(g.buf, b[:]...)
}

func (g *x64Gen) curVA() uint64 { return g.baseVA + uint64(len(g.buf)) }

// --- Low-level x86-64 encoding primitives ---

func rex(w, r, x, b bool) byte {
	v := byte(0x40)
	if w {
		v |= 0x08
	}
	if r {
		v |= 0x04
	}
	if x {
		v |= 0x02
	}
	if b {
		v |= 0x01
	}
	return v
}

func (g *x64Gen) emitRex(w bool, reg, idx, rm uint8) {
	rBit := reg >= 8 && reg != x86.RegNone
	xBit := idx >= 8 && idx != x86.RegNone
	bBit := rm >= 8 && rm != x86.RegNone
	if w || rBit || xBit || bBit {
		g.emit(rex(w, rBit, xBit, bBit))
	}
}

func (g *x64Gen) emitRexByte(reg, idx, rm uint8) {
	rBit := reg >= 8 && reg != x86.RegNone
	xBit := idx >= 8 && idx != x86.RegNone
	bBit := rm >= 8 && rm != x86.RegNone
	need := rBit || xBit || bBit || (reg >= 4 && reg <= 7) || (rm >= 4 && rm <= 7)
	if need {
		g.emit(rex(false, rBit, xBit, bBit))
	}
}

func (g *x64Gen) emitSegPrefix(seg uint8) {
	switch seg {
	case x86.SegFS:
		g.emit(0x64)
	case x86.SegGS:
		g.emit(0x65)
	case x86.SegES:
		g.emit(0x26)
	case x86.SegCS:
		g.emit(0x2E)
	case x86.SegSS:
		g.emit(0x36)
	case x86.SegDS:
		g.emit(0x3E)
	}
}

// emitModRMDisp emits ModRM (+ SIB if base&7==4) + disp8/disp32 for [base + disp].
func (g *x64Gen) emitModRMDisp(regField uint8, base uint8, disp int32) {
	r3 := regField & 7
	b3 := base & 7
	needSIB := b3 == 4
	if disp == 0 && b3 != 5 {
		g.emit((0 << 6) | (r3 << 3) | b3)
		if needSIB {
			g.emit(0x24)
		}
		return
	}
	if disp >= -128 && disp <= 127 {
		g.emit((1 << 6) | (r3 << 3) | b3)
		if needSIB {
			g.emit(0x24)
		}
		g.emit(byte(int8(disp)))
		return
	}
	g.emit((2 << 6) | (r3 << 3) | b3)
	if needSIB {
		g.emit(0x24)
	}
	g.emitU32(uint32(disp))
}

func (g *x64Gen) pushReg(r uint8) {
	if r >= 8 {
		g.emit(0x41)
	}
	g.emit(0x50 + (r & 7))
}

func (g *x64Gen) popReg(r uint8) {
	if r >= 8 {
		g.emit(0x41)
	}
	g.emit(0x58 + (r & 7))
}

// movRR64 emits `mov dst, src` (64-bit).
func (g *x64Gen) movRR64(dst, src uint8) {
	if dst == src {
		return
	}
	g.emitRex(true, src, x86.RegNone, dst)
	g.emit(0x89, 0xC0|((src&7)<<3)|(dst&7))
}

// movImm64 emits minimal mov dst, imm64.
func (g *x64Gen) movImm64(dst uint8, val uint64) {
	if val == 0 {
		// xor r32, r32 (zero-extends to 64-bit)
		g.emitRex(false, dst, x86.RegNone, dst)
		g.emit(0x31, 0xC0|((dst&7)<<3)|(dst&7))
		return
	}
	if val <= 0xFFFFFFFF {
		// mov r32, imm32 (zero-extends to 64-bit)
		g.emitRex(false, x86.RegNone, x86.RegNone, dst)
		g.emit(0xB8+(dst&7))
		g.emitU32(uint32(val))
		return
	}
	if int64(val) >= -0x80000000 && int64(val) <= 0x7FFFFFFF {
		// mov r64, sign-extended imm32
		g.emitRex(true, x86.RegNone, x86.RegNone, dst)
		g.emit(0xC7, 0xC0|(dst&7))
		g.emitU32(uint32(val))
		return
	}
	// movabs r64, imm64
	g.emitRex(true, x86.RegNone, x86.RegNone, dst)
	g.emit(0xB8 + (dst & 7))
	g.emitU64(val)
}

// loadMem64 emits `mov dst, [base + disp]` (64-bit).
func (g *x64Gen) loadMem64(dst, base uint8, disp int32) {
	g.emitRex(true, dst, x86.RegNone, base)
	g.emit(0x8B)
	g.emitModRMDisp(dst, base, disp)
}

// storeMem64 emits `mov [base + disp], src` (64-bit).
func (g *x64Gen) storeMem64(base uint8, disp int32, src uint8) {
	g.emitRex(true, src, x86.RegNone, base)
	g.emit(0x89)
	g.emitModRMDisp(src, base, disp)
}

// loadSizedMem loads width-bit value (8/16/32/64) from [seg:addrReg + disp] into dst, zero-extended to 64-bit.
func (g *x64Gen) loadSizedMem(dst, addrReg uint8, disp int32, width, seg uint8) {
	g.emitSegPrefix(seg)
	switch width {
	case 8:
		// movzx dst32, byte [addrReg+disp] (zero-extends to 64-bit)
		g.emitRex(false, dst, x86.RegNone, addrReg)
		g.emit(0x0F, 0xB6)
		g.emitModRMDisp(dst, addrReg, disp)
	case 16:
		// movzx dst32, word [addrReg+disp]
		g.emitRex(false, dst, x86.RegNone, addrReg)
		g.emit(0x0F, 0xB7)
		g.emitModRMDisp(dst, addrReg, disp)
	case 32:
		// mov dst32, dword [addrReg+disp] (zero-extends to 64-bit)
		g.emitRex(false, dst, x86.RegNone, addrReg)
		g.emit(0x8B)
		g.emitModRMDisp(dst, addrReg, disp)
	default:
		// mov dst64, qword [addrReg+disp]
		g.emitRex(true, dst, x86.RegNone, addrReg)
		g.emit(0x8B)
		g.emitModRMDisp(dst, addrReg, disp)
	}
}

// storeSizedMem stores width-bit value from valReg into [seg:addrReg + disp].
func (g *x64Gen) storeSizedMem(addrReg uint8, disp int32, valReg uint8, width, seg uint8) {
	g.emitSegPrefix(seg)
	switch width {
	case 8:
		g.emitRexByte(valReg, x86.RegNone, addrReg)
		g.emit(0x88)
		g.emitModRMDisp(valReg, addrReg, disp)
	case 16:
		g.emit(0x66)
		g.emitRex(false, valReg, x86.RegNone, addrReg)
		g.emit(0x89)
		g.emitModRMDisp(valReg, addrReg, disp)
	case 32:
		g.emitRex(false, valReg, x86.RegNone, addrReg)
		g.emit(0x89)
		g.emitModRMDisp(valReg, addrReg, disp)
	default:
		g.emitRex(true, valReg, x86.RegNone, addrReg)
		g.emit(0x89)
		g.emitModRMDisp(valReg, addrReg, disp)
	}
}

// maskWidth zero-truncates reg to width bits (8/16/32/64).
func (g *x64Gen) maskWidth(reg uint8, width uint8) {
	switch width {
	case 8:
		// movzx r32, r8
		g.emitRexByte(reg, x86.RegNone, reg)
		g.emit(0x0F, 0xB6, 0xC0|((reg&7)<<3)|(reg&7))
	case 16:
		// movzx r32, r16
		g.emitRex(false, reg, x86.RegNone, reg)
		g.emit(0x0F, 0xB7, 0xC0|((reg&7)<<3)|(reg&7))
	case 32:
		// mov r32, r32 (clears upper 32 bits)
		g.emitRex(false, reg, x86.RegNone, reg)
		g.emit(0x89, 0xC0|((reg&7)<<3)|(reg&7))
	}
}

// signExtendWidth sign-extends low srcBits of reg to dstBits (zero-extended above dstBits if dstBits < 64).
func (g *x64Gen) signExtend(reg uint8, srcBits, dstBits uint8) {
	if srcBits >= dstBits {
		g.maskWidth(reg, dstBits)
		return
	}
	w64 := dstBits >= 64
	switch srcBits {
	case 8:
		if w64 {
			g.emitRex(true, reg, x86.RegNone, reg)
		} else {
			g.emitRexByte(reg, x86.RegNone, reg)
		}
		g.emit(0x0F, 0xBE, 0xC0|((reg&7)<<3)|(reg&7))
	case 16:
		g.emitRex(w64, reg, x86.RegNone, reg)
		g.emit(0x0F, 0xBF, 0xC0|((reg&7)<<3)|(reg&7))
	case 32:
		if w64 {
			// movsxd r64, r32
			g.emitRex(true, reg, x86.RegNone, reg)
			g.emit(0x63, 0xC0|((reg&7)<<3)|(reg&7))
		}
	}
	if dstBits < 64 {
		g.maskWidth(reg, dstBits)
	}
}

// aluRR emits `op dst, src` for 64-bit registers using primary opcode (01=add, 29=sub, 21=and, 09=or, 31=xor, 39=cmp).
func (g *x64Gen) aluRR64(opcode byte, dst, src uint8) {
	g.emitRex(true, src, x86.RegNone, dst)
	g.emit(opcode, 0xC0|((src&7)<<3)|(dst&7))
}

func (g *x64Gen) aluRRWidth(opcode byte, width uint8, dst, src uint8) {
	switch width {
	case 8:
		// 8-bit opcode is opcode - 1 (e.g. 0x39 -> 0x38)
		g.emitRexByte(src, x86.RegNone, dst)
		g.emit(opcode-1, 0xC0|((src&7)<<3)|(dst&7))
	case 16:
		g.emit(0x66)
		g.emitRex(false, src, x86.RegNone, dst)
		g.emit(opcode, 0xC0|((src&7)<<3)|(dst&7))
	case 32:
		g.emitRex(false, src, x86.RegNone, dst)
		g.emit(opcode, 0xC0|((src&7)<<3)|(dst&7))
	default:
		g.aluRR64(opcode, dst, src)
	}
}

func (g *x64Gen) aluImm64(regOp uint8, dst uint8, imm int32) {
	if imm >= -128 && imm <= 127 {
		g.emitRex(true, x86.RegNone, x86.RegNone, dst)
		g.emit(0x83, 0xC0|((regOp&7)<<3)|(dst&7), byte(int8(imm)))
		return
	}
	g.emitRex(true, x86.RegNone, x86.RegNone, dst)
	g.emit(0x81, 0xC0|((regOp&7)<<3)|(dst&7))
	g.emitU32(uint32(imm))
}

// shiftByCL emits shift/rotate (regOp: 4=SHL, 5=SHR, 7=SAR, 0=ROL, 1=ROR) of dst by CL at given bit width.
func (g *x64Gen) shiftByCL(regOp uint8, width uint8, dst uint8) {
	switch width {
	case 8:
		g.emitRexByte(x86.RegNone, x86.RegNone, dst)
		g.emit(0xD2, 0xC0|((regOp&7)<<3)|(dst&7))
		g.maskWidth(dst, 8)
	case 16:
		g.emit(0x66)
		g.emitRex(false, x86.RegNone, x86.RegNone, dst)
		g.emit(0xD3, 0xC0|((regOp&7)<<3)|(dst&7))
		g.maskWidth(dst, 16)
	case 32:
		g.emitRex(false, x86.RegNone, x86.RegNone, dst)
		g.emit(0xD3, 0xC0|((regOp&7)<<3)|(dst&7))
	default:
		g.emitRex(true, x86.RegNone, x86.RegNone, dst)
		g.emit(0xD3, 0xC0|((regOp&7)<<3)|(dst&7))
	}
}

func (g *x64Gen) shiftByImm(regOp uint8, width uint8, dst uint8, amt uint8) {
	if amt == 0 {
		g.maskWidth(dst, width)
		return
	}
	switch width {
	case 8:
		g.emitRexByte(x86.RegNone, x86.RegNone, dst)
		g.emit(0xC0, 0xC0|((regOp&7)<<3)|(dst&7), amt)
		g.maskWidth(dst, 8)
	case 16:
		g.emit(0x66)
		g.emitRex(false, x86.RegNone, x86.RegNone, dst)
		g.emit(0xC1, 0xC0|((regOp&7)<<3)|(dst&7), amt)
		g.maskWidth(dst, 16)
	case 32:
		g.emitRex(false, x86.RegNone, x86.RegNone, dst)
		g.emit(0xC1, 0xC0|((regOp&7)<<3)|(dst&7), amt)
	default:
		g.emitRex(true, x86.RegNone, x86.RegNone, dst)
		g.emit(0xC1, 0xC0|((regOp&7)<<3)|(dst&7), amt)
	}
}

func (g *x64Gen) imulRR64(dst, src uint8) {
	g.emitRex(true, dst, x86.RegNone, src)
	g.emit(0x0F, 0xAF, 0xC0|((dst&7)<<3)|(src&7))
}

func (g *x64Gen) imulRImm64(dst, src uint8, imm int32) {
	g.emitRex(true, dst, x86.RegNone, src)
	if imm >= -128 && imm <= 127 {
		g.emit(0x6B, 0xC0|((dst&7)<<3)|(src&7), byte(int8(imm)))
	} else {
		g.emit(0x69, 0xC0|((dst&7)<<3)|(src&7))
		g.emitU32(uint32(imm))
	}
}

func (g *x64Gen) emitJmpBB(bb int) {
	g.emit(0xE9)
	patchOff := len(g.buf)
	g.emitU32(0)
	g.fixups = append(g.fixups, rel32Fixup{patchOff: patchOff, nextOff: len(g.buf), targetBB: bb})
}

func (g *x64Gen) emitJccBB(cc uint8, bb int) {
	g.emit(0x0F, 0x80+(cc&0xF))
	patchOff := len(g.buf)
	g.emitU32(0)
	g.fixups = append(g.fixups, rel32Fixup{patchOff: patchOff, nextOff: len(g.buf), targetBB: bb})
}

func (g *x64Gen) emitRet(stackPop uint16) {
	if stackPop == 0 {
		g.emit(0xC3)
	} else {
		g.emit(0xC2)
		g.emitU16(stackPop)
	}
}

func (g *x64Gen) patchFixups() error {
	for _, f := range g.fixups {
		if f.targetBB < 0 || f.targetBB >= len(g.blockOffs) || g.blockOffs[f.targetBB] < 0 {
			return fmt.Errorf("x64 codegen: invalid branch target BB %d", f.targetBB)
		}
		rel := int64(g.blockOffs[f.targetBB]) - int64(f.nextOff)
		if rel < -0x80000000 || rel > 0x7FFFFFFF {
			return fmt.Errorf("x64 codegen: rel32 branch overflow (%d)", rel)
		}
		binary.LittleEndian.PutUint32(g.buf[f.patchOff:], uint32(int32(rel)))
	}
	return nil
}

// --- High-level x86-64 IR compiler ---

func (g *x64Gen) compile() ([]byte, error) {
	// Analyze function requirements to decide between compact zero-frame fast path
	// and general frame-based compilation (supports arbitrary CFGs, loops, calls,
	// pointer loads/stores, parallel OutRegs, and callee-saved preservation).
	g.analyze()

	if !g.useFrame {
		if err := g.compileFastSingleBlock(); err != nil {
			// Fall back safely to general framed path if fast path rejects an edge case.
			g.buf = g.buf[:0]
			g.fixups = g.fixups[:0]
			g.useFrame = true
		} else {
			return g.buf, nil
		}
	}

	return g.compileFramed()
}

func (g *x64Gen) analyze() {
	var maxSlot int32 = -1
	var maxCalls int32
	var entryMask uint16
	var outMask uint16
	hasStore := false
	hasCall := false
	hasStackIn := false
	hasDivOrShiftReg := false

	walkExpr := func(id ExprID) {}
	seen := make(map[ExprID]bool)
	walkExpr = func(id ExprID) {
		if id == ExprInvalid || seen[id] {
			return
		}
		seen[id] = true
		e := g.arena.Get(id)
		if e.Op == EInvalid {
			return
		}
		switch e.Op {
		case ERegIn:
			if e.Aux < 16 {
				entryMask |= 1 << e.Aux
			}
		case EStackIn:
			hasStackIn = true
		case EUDiv, ESDiv:
			hasDivOrShiftReg = true
		case EShl, EShr, ESar, ERol, ERor:
			if g.arena.Get(e.B).Op != EConst {
				hasDivOrShiftReg = true
			}
		case ECallRet:
			hasCall = true
		}
		walkExpr(e.A)
		walkExpr(e.B)
		walkExpr(e.C)
	}

	for _, bb := range g.fn.Blocks {
		if bb == nil {
			continue
		}
		callsInBB := int32(0)
		for _, st := range bb.Stmts {
			switch st.Kind {
			case StmtAssign:
				if st.DstSlot >= 0 && int32(st.DstSlot) > maxSlot {
					maxSlot = int32(st.DstSlot)
				}
				walkExpr(st.Val)
			case StmtStore:
				hasStore = true
				walkExpr(st.Addr)
				walkExpr(st.Val)
			case StmtCall:
				hasCall = true
				callsInBB++
				walkExpr(st.Addr)
				walkExpr(st.Val)
			}
		}
		if callsInBB > maxCalls {
			maxCalls = callsInBB
		}
		walkExpr(bb.Cond)
		for r := 0; r < 16; r++ {
			if bb.OutRegs[r] != ExprInvalid {
				outMask |= 1 << r
				walkExpr(bb.OutRegs[r])
			}
		}
	}

	g.maxSlots = maxSlot + 1
	g.maxCalls = maxCalls
	g.hasCalls = hasCall
	g.entrySnapReg = entryMask
	g.liveOutMask = outMask

	// Decide whether we can use the ultra-compact zero-frame fast path:
	// - Single basic block ending in TermRet
	// - No StmtCall, no StmtStore, no virtual slots, no div/variable-shift
	// - At most RAX written in OutRegs (or no cyclic register swaps), and no callee-saved regs written
	if len(g.fn.Blocks) == 1 && g.fn.Blocks[0] != nil && g.fn.Blocks[0].Term == TermRet &&
		!hasCall && !hasStore && !hasStackIn && g.maxSlots == 0 && !hasDivOrShiftReg &&
		len(g.fn.Blocks[0].Stmts) == 0 && (outMask & ^uint16(1<<x86.RAX)) == 0 {
		g.useFrame = false
		return
	}
	g.useFrame = true
}

// compileFastSingleBlock emits ultra-compact zero-frame code for pure leaf expressions
// returning in RAX (e.g. `func_arith` in 15_virt_only_nasm_x64.exe & 18_pack_virt_c100_nasm_x64.exe).
// Uses only caller-saved scratch registers (RAX, R10, R11) and stack push/pop for deep subtrees,
// so callee-saved registers and input arg registers (RCX, RDX, R8, R9) are never clobbered!
func (g *x64Gen) compileFastSingleBlock() error {
	bb := g.fn.Blocks[0]
	retExpr := bb.OutRegs[x86.RAX]
	if retExpr != ExprInvalid {
		// Make sure retExpr doesn't reference RSP or R10/R11 (which we use as scratch).
		if g.exprUsesReg(retExpr, x86.RSP) || g.exprUsesReg(retExpr, x86.R10) || g.exprUsesReg(retExpr, x86.R11) {
			return fmt.Errorf("fast path uses scratch reg")
		}
		if err := g.emitFastExprToRAX(retExpr); err != nil {
			return err
		}
	}
	g.emitRet(bb.StackPop)
	return nil
}

func (g *x64Gen) exprUsesReg(id ExprID, target uint8) bool {
	seen := make(map[ExprID]bool)
	var walk func(ExprID) bool
	walk = func(cur ExprID) bool {
		if cur == ExprInvalid || seen[cur] {
			return false
		}
		seen[cur] = true
		e := g.arena.Get(cur)
		if e.Op == EInvalid {
			return false
		}
		if e.Op == ERegIn && e.Aux == target {
			return true
		}
		return walk(e.A) || walk(e.B) || walk(e.C)
	}
	return walk(id)
}

func (g *x64Gen) emitFastExprToRAX(id ExprID) error {
	if len(g.buf) > maxEmitCodeBytes {
		return fmt.Errorf("x64 fast: emitted code exceeded %d bytes (deep shared DAG)", maxEmitCodeBytes)
	}
	if g.exprDepth >= maxEmitDepth {
		return fmt.Errorf("x64 fast: expression depth exceeded %d", maxEmitDepth)
	}
	g.exprDepth++
	defer func() { g.exprDepth-- }()
	e := g.arena.Get(id)
	if e.Op == EInvalid {
		return fmt.Errorf("x64 fast: invalid expr %d", id)
	}
	w := e.Width
	if w == 0 {
		w = 64
	}
	switch e.Op {
	case EConst:
		g.movImm64(x86.RAX, e.Imm&maskForWidth(w))
		return nil
	case ERegIn:
		if e.Aux >= 16 {
			return fmt.Errorf("x64 fast: bad reg %d", e.Aux)
		}
		g.movRR64(x86.RAX, e.Aux)
		g.maskWidth(x86.RAX, w)
		return nil
	case ENot:
		if err := g.emitFastExprToRAX(e.A); err != nil {
			return err
		}
		g.emit(0x48, 0xF7, 0xD0) // not rax
		g.maskWidth(x86.RAX, w)
		return nil
	case ENeg:
		if err := g.emitFastExprToRAX(e.A); err != nil {
			return err
		}
		g.emit(0x48, 0xF7, 0xD8) // neg rax
		g.maskWidth(x86.RAX, w)
		return nil
	case EZExt:
		if err := g.emitFastExprToRAX(e.A); err != nil {
			return err
		}
		ae := g.arena.Get(e.A)
		if ae.Op != EInvalid && ae.Width != 0 {
			g.maskWidth(x86.RAX, ae.Width)
		}
		g.maskWidth(x86.RAX, w)
		return nil
	case ETrunc:
		if err := g.emitFastExprToRAX(e.A); err != nil {
			return err
		}
		g.maskWidth(x86.RAX, w)
		return nil
	case ESExt:
		if err := g.emitFastExprToRAX(e.A); err != nil {
			return err
		}
		ae := g.arena.Get(e.A)
		srcW := uint8(64)
		if ae.Op != EInvalid && ae.Width != 0 {
			srcW = ae.Width
		}
		g.signExtend(x86.RAX, srcW, w)
		return nil
	case ELoad:
		if err := g.emitFastExprToRAX(e.A); err != nil {
			return err
		}
		g.loadSizedMem(x86.RAX, x86.RAX, 0, w, e.Aux)
		return nil
	case EAdd, ESub, EAnd, EOr, EXor, EMul, EIMul:
		// Peephole: right operand is small constant
		be := g.arena.Get(e.B)
		if be.Op == EConst && int64(be.Imm) >= -0x80000000 && int64(be.Imm) <= 0x7FFFFFFF {
			if err := g.emitFastExprToRAX(e.A); err != nil {
				return err
			}
			imm := int32(be.Imm)
			switch e.Op {
			case EAdd:
				g.aluImm64(0, x86.RAX, imm)
			case ESub:
				g.aluImm64(5, x86.RAX, imm)
			case EAnd:
				g.aluImm64(4, x86.RAX, imm)
			case EOr:
				g.aluImm64(1, x86.RAX, imm)
			case EXor:
				g.aluImm64(6, x86.RAX, imm)
			case EMul, EIMul:
				g.imulRImm64(x86.RAX, x86.RAX, imm)
			}
			g.maskWidth(x86.RAX, w)
			return nil
		}
		if err := g.emitFastExprToRAX(e.A); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFastExprToRAX(e.B); err != nil {
			return err
		}
		g.movRR64(x86.R10, x86.RAX)
		g.popReg(x86.RAX)
		switch e.Op {
		case EAdd:
			g.aluRR64(0x01, x86.RAX, x86.R10)
		case ESub:
			g.aluRR64(0x29, x86.RAX, x86.R10)
		case EAnd:
			g.aluRR64(0x21, x86.RAX, x86.R10)
		case EOr:
			g.aluRR64(0x09, x86.RAX, x86.R10)
		case EXor:
			g.aluRR64(0x31, x86.RAX, x86.R10)
		case EMul, EIMul:
			g.imulRR64(x86.RAX, x86.R10)
		}
		g.maskWidth(x86.RAX, w)
		return nil
	case EShl, EShr, ESar, ERol, ERor:
		be := g.arena.Get(e.B)
		if be.Op != EConst {
			return fmt.Errorf("x64 fast: non-const shift")
		}
		if err := g.emitFastExprToRAX(e.A); err != nil {
			return err
		}
		var op uint8
		switch e.Op {
		case EShl:
			op = 4
		case EShr:
			op = 5
		case ESar:
			op = 7
		case ERol:
			op = 0
		case ERor:
			op = 1
		}
		g.shiftByImm(op, w, x86.RAX, uint8(be.Imm&63))
		return nil
	default:
		return fmt.Errorf("x64 fast: fallback for op %d", e.Op)
	}
}

// compileFramed emits a completely general, ABI-agnostic x86-64 function with an RBP frame.
//
// Invariants maintained across every basic block:
//   - RBP holds the frame anchor:
//       [rbp + 0]            = caller's original RBP
//       [rbp + 8]            = return address (entry_RSP + 0)
//       [rbp + 8 + off]      = [entry_RSP + off]  (for any EStackIn(off))
//   - At entry to EVERY basic block, the 16 architectural registers live in their
//     real hardware GPRs EXCEPT RBP (stored at [rbp - regSnapOff - 8*RBP]) and
//     RSP (known to be entry_RSP = rbp + 8).
//   - At the start of each basic block, we snapshot all hardware GPRs into
//     [rbp - regSnapOff - 8*r] so every ERegIn(r) expression inside the block reads
//     the exact block-entry value regardless of expression evaluation order or calls!
//   - At block exit, we evaluate every modified OutRegs[r] into the staging buffer
//     [rbp - tmpRegOff - 8*r] (preserving parallel-assignment semantics!), evaluate
//     any TermBr condition from the block-entry snapshot, then commit modified regs
//     back to hardware GPRs (and RBP's slot if OutRegs[RBP] was modified) before
//     branching or returning!
func (g *x64Gen) compileFramed() ([]byte, error) {
	// Layout negative offsets from RBP:
	//   [rbp - 8] .. [rbp - 128]   : regSnap[0..15]  (16 * 8 = 128 bytes)
	//   [rbp - 136] .. [rbp - 256] : tmpReg[0..15]   (16 * 8 = 128 bytes)
	//   [rbp - 264] ..             : virtual slots (maxSlots * 8)
	//   ...                        : call return snapshots (maxCalls * 16 * 8)
	//   + 32 bytes Win64 shadow space at bottom if hasCalls
	g.regSnapOff = 8
	g.tmpRegOff = g.regSnapOff + 16*8
	g.slotBaseOff = g.tmpRegOff + 16*8
	g.callBaseOff = g.slotBaseOff + g.maxSlots*8
	total := g.callBaseOff + g.maxCalls*16*8
	if g.hasCalls {
		total += 32 // Win64 home/shadow space
	}
	// After `push rbp`, RSP is 16-byte aligned (since entry RSP was 8 mod 16).
	// Keep frameSize a multiple of 16 so RSP stays 16-byte aligned for all CALLs!
	if total%16 != 0 {
		total += 16 - (total % 16)
	}
	g.frameSize = total

	// --- Function Prologue ---
	// push rbp; mov rbp, rsp; sub rsp, frameSize
	g.pushReg(x86.RBP)
	g.movRR64(x86.RBP, x86.RSP)
	g.aluImm64(5, x86.RSP, g.frameSize)
	// Save all live hardware GPRs into regSnap[0..15], with special handling for RBP and RSP.
	g.emitSaveRegsToSnap(true)

	// Emit each basic block in order.
	for bi, bb := range g.fn.Blocks {
		g.blockOffs[bi] = len(g.buf)
		if bb == nil {
			g.emitFramedEpilogue(0)
			continue
		}
		if bi > 0 {
			// On entry to non-entry blocks, hardware GPRs (except RBP/RSP) hold the
			// live values from the predecessor; snapshot them into regSnap (leaving
			// regSnap[RBP] and regSnap[RSP] intact since they already hold logical RBP/RSP).
			g.emitSaveRegsToSnap(false)
		}
		if err := g.emitFramedBlock(bi, bb); err != nil {
			return nil, fmt.Errorf("x64 block %d: %w", bi, err)
		}
	}

	if err := g.patchFixups(); err != nil {
		return nil, err
	}
	return g.buf, nil
}

func (g *x64Gen) regSnapDisp(r uint8) int32 { return -(g.regSnapOff + int32(r)*8) }
func (g *x64Gen) tmpRegDisp(r uint8) int32  { return -(g.tmpRegOff + int32(r)*8) }
func (g *x64Gen) slotDisp(slot int32) int32 { return -(g.slotBaseOff + slot*8) }
func (g *x64Gen) callRegDisp(callIdx int32, r uint8) int32 {
	return -(g.callBaseOff + (callIdx*16+int32(r))*8)
}

func (g *x64Gen) emitSaveRegsToSnap(isFuncEntry bool) {
	for r := uint8(0); r < 16; r++ {
		if r == x86.RBP || r == x86.RSP {
			continue
		}
		g.storeMem64(x86.RBP, g.regSnapDisp(r), r)
	}
	if isFuncEntry {
		// Logical RBP = caller's original RBP stored at [rbp + 0]
		g.loadMem64(x86.RAX, x86.RBP, 0)
		g.storeMem64(x86.RBP, g.regSnapDisp(x86.RBP), x86.RAX)
		// Logical RSP = entry_RSP = rbp + 8 (lea rax, [rbp + 8])
		g.emit(0x48, 0x8D, 0x45, 0x08)
		g.storeMem64(x86.RBP, g.regSnapDisp(x86.RSP), x86.RAX)
	}
}

func (g *x64Gen) emitFramedBlock(bi int, bb *IRBlock) error {
	callIdx := int32(0)
	// Map of pre-call StmtAssign(DstSlot=-1, DstReg=r) staged for the next StmtCall.
	callArgRegs := make(map[uint8]bool)

	for _, st := range bb.Stmts {
		switch st.Kind {
		case StmtAssign:
			if err := g.emitFramedExprToRAX(st.Val); err != nil {
				return err
			}
			if st.DstSlot >= 0 {
				g.storeMem64(x86.RBP, g.slotDisp(int32(st.DstSlot)), x86.RAX)
			} else if st.DstReg < 16 {
				// Pre-call architectural arg staging: write into tmpReg[DstReg]
				g.storeMem64(x86.RBP, g.tmpRegDisp(st.DstReg), x86.RAX)
				callArgRegs[st.DstReg] = true
			}

		case StmtStore:
			if err := g.emitFramedExprToRAX(st.Addr); err != nil {
				return err
			}
			g.pushReg(x86.RAX)
			if err := g.emitFramedExprToRAX(st.Val); err != nil {
				return err
			}
			g.popReg(x86.RDX) // RDX = addr, RAX = val
			w := st.Width
			if w == 0 {
				w = 64
			}
			g.storeSizedMem(x86.RDX, 0, x86.RAX, w, st.Seg)

		case StmtCall:
			if err := g.emitFramedCall(st, callIdx, callArgRegs); err != nil {
				return err
			}
			clear(callArgRegs)
			callIdx++
		}
	}

	// Evaluate all modified OutRegs[r] into tmpReg[r] (parallel assignment!).
	// Note: expressions read regSnap[r] (block entry), so order of evaluation doesn't interfere.
	var modifiedRegs []uint8
	for r := uint8(0); r < 16; r++ {
		if bb.OutRegs[r] == ExprInvalid {
			continue
		}
		if err := g.emitFramedExprToRAX(bb.OutRegs[r]); err != nil {
			return err
		}
		g.storeMem64(x86.RBP, g.tmpRegDisp(r), x86.RAX)
		modifiedRegs = append(modifiedRegs, r)
	}

	// If conditional branch, evaluate condition into R11 BEFORE loading live OutRegs into GPRs.
	// Also fuse ECmp(A, B, cc) directly into CMP + Jcc when possible!
	var condFused bool
	var fusedCC uint8
	if bb.Term == TermBr {
		ce := g.arena.Get(bb.Cond)
		if ce.Op == ECmp {
			if err := g.emitFramedExprToRAX(ce.A); err != nil {
				return err
			}
			g.pushReg(x86.RAX)
			if err := g.emitFramedExprToRAX(ce.B); err != nil {
				return err
			}
			g.movRR64(x86.RCX, x86.RAX)
			g.popReg(x86.RAX)
			cmpW := ce.Width
			if ae := g.arena.Get(ce.A); ae.Op != EInvalid && ae.Width != 0 {
				cmpW = ae.Width
			}
			if cmpW == 0 {
				cmpW = 64
			}
			g.aluRRWidth(0x39, cmpW, x86.RAX, x86.RCX) // cmp A, B
			condFused = true
			fusedCC = ce.Aux & 0xF
		} else {
			if err := g.emitFramedExprToRAX(bb.Cond); err != nil {
				return err
			}
			// test rax, rax (sets ZF=1 iff cond==0; preserved across MOVs!)
			g.emit(0x48, 0x85, 0xC0)
			condFused = true
			fusedCC = x86.CC_NE
		}
	}

	// Commit registers (using ONLY MOV instructions so RFLAGS from CMP/TEST above is preserved!):
	// First load unmodified regs from regSnap, then overwrite modified regs from tmpReg.
	// Note: for RBP & RSP, update regSnap[RBP]/regSnap[RSP] (and for TermRet, RBP is restored from regSnap[RBP]).
	modifiedSet := uint16(0)
	for _, r := range modifiedRegs {
		modifiedSet |= 1 << r
	}
	// Update logical RBP/RSP slots if modified.
	if (modifiedSet & (1 << x86.RBP)) != 0 {
		g.loadMem64(x86.RAX, x86.RBP, g.tmpRegDisp(x86.RBP))
		g.storeMem64(x86.RBP, g.regSnapDisp(x86.RBP), x86.RAX)
	}
	if (modifiedSet & (1 << x86.RSP)) != 0 {
		g.loadMem64(x86.RAX, x86.RBP, g.tmpRegDisp(x86.RSP))
		g.storeMem64(x86.RBP, g.regSnapDisp(x86.RSP), x86.RAX)
	}

	// Load all hardware GPRs (except RBP and RSP) from tmpReg (if modified) or regSnap (if unchanged).
	for r := uint8(0); r < 16; r++ {
		if r == x86.RBP || r == x86.RSP {
			continue
		}
		if (modifiedSet & (1 << r)) != 0 {
			g.loadMem64(r, x86.RBP, g.tmpRegDisp(r))
		} else {
			g.loadMem64(r, x86.RBP, g.regSnapDisp(r))
		}
	}

	// Emit block terminator.
	switch bb.Term {
	case TermRet:
		g.emitFramedEpilogue(bb.StackPop)
	case TermJmp:
		if bb.TrueBB != bi+1 {
			g.emitJmpBB(bb.TrueBB)
		}
	case TermBr:
		if condFused {
			if bb.FalseBB == bi+1 {
				g.emitJccBB(fusedCC, bb.TrueBB)
			} else if bb.TrueBB == bi+1 {
				g.emitJccBB(fusedCC^1, bb.FalseBB)
			} else {
				g.emitJccBB(fusedCC, bb.TrueBB)
				g.emitJmpBB(bb.FalseBB)
			}
		} else {
			g.emitJmpBB(bb.TrueBB)
		}
	case TermIndirect:
		return fmt.Errorf("x64 codegen: indirect jump terminator unsupported for patching")
	default:
		g.emitFramedEpilogue(bb.StackPop)
	}
	return nil
}

func (g *x64Gen) emitFramedEpilogue(stackPop uint16) {
	// Write final logical RBP (from regSnap[RBP]) back to [rbp + 0] so `pop rbp` restores
	// either caller's original RBP or any explicit OutRegs[RBP] update!
	// Wait: we must not clobber any live return register (e.g. RAX)!
	// Only overwrite [rbp + 0] if OutRegs ever modified RBP; otherwise [rbp + 0] is already caller's RBP!
	if (g.liveOutMask & (1 << x86.RBP)) != 0 {
		// mov rsp, rbp; mov rbp, [rbp - regSnapOff - 8*RBP]; add rsp, 8; ret
		g.movRR64(x86.RSP, x86.RBP)
		g.loadMem64(x86.RBP, x86.RBP, g.regSnapDisp(x86.RBP))
		// Pop the saved-rbp slot without clobbering any register (lea rsp, [rsp + 8])
		g.emit(0x48, 0x8D, 0x64, 0x24, 0x08)
		g.emitRet(stackPop)
		return
	}
	// Standard clean epilogue: mov rsp, rbp; pop rbp; ret [stackPop]
	g.movRR64(x86.RSP, x86.RBP)
	g.popReg(x86.RBP)
	g.emitRet(stackPop)
}

func (g *x64Gen) emitFramedCall(st IRStmt, callIdx int32, stagedArgs map[uint8]bool) error {
	// Load all non-RBP/RSP registers from either stagedArgs (tmpReg) or block-entry snapshot (regSnap).
	// Compute indirect target (if any) BEFORE loading call argument registers, storing it in R11
	// (Wait: what if R11 is a staged arg? Store target on stack or use `[rbp - ...]`?
	// Even better: if indirect, push target, load args, call qword [rsp], add rsp, 8?
	// Pushing 8 bytes breaks 16-byte alignment before CALL, so allocate a 16-byte aligned slot:
	// sub rsp, 16; mov [rsp], target; ... call [rsp]; add rsp, 16 -> preserves 16-byte alignment!).
	hasIndTarget := false
	isMemInd := false
	if st.TargetVA == 0 {
		if st.Addr != ExprInvalid {
			if err := g.emitFramedExprToRAX(st.Addr); err != nil {
				return err
			}
			hasIndTarget = true
			isMemInd = true
		} else if st.Val != ExprInvalid {
			if err := g.emitFramedExprToRAX(st.Val); err != nil {
				return err
			}
			hasIndTarget = true
		} else {
			return fmt.Errorf("x64 StmtCall: missing target")
		}
		if isMemInd {
			// Load function pointer from [rax] (e.g. IAT slot)
			g.loadMem64(x86.RAX, x86.RAX, 0)
		}
		// Save resolved target pointer at [rsp + 0x20]? No, reserve 16 bytes below shadow space?
		// Reserve 16 bytes above shadow space: sub rsp, 16; mov [rsp+8], rax (Wait: Win64 shadow space
		// MUST be directly at [rsp .. rsp+31] at the CALL instruction!).
		// So place target in RAX if not staged, or use a dedicated slot in frame!
		// Wait: we have [rbp - tmpRegOff - 8*RSP] unused during call — store target right at [rbp - tmpRegOff - 8*RSP]!
		g.storeMem64(x86.RBP, g.tmpRegDisp(x86.RSP), x86.RAX)
	}

	// Restore argument & caller regs from stagedArgs / regSnap.
	for r := uint8(0); r < 16; r++ {
		if r == x86.RBP || r == x86.RSP {
			continue
		}
		if stagedArgs[r] {
			g.loadMem64(r, x86.RBP, g.tmpRegDisp(r))
		} else {
			g.loadMem64(r, x86.RBP, g.regSnapDisp(r))
		}
	}

	// Emit the CALL instruction.
	if hasIndTarget {
		// call qword ptr [rbp + tmpRegDisp(RSP)]
		g.emit(0xFF)
		g.emitModRMDisp(2, x86.RBP, g.tmpRegDisp(x86.RSP))
	} else {
		// Direct call to st.TargetVA via rel32 if within ±2GB, else via [rbp + tmpRegDisp(RSP)]
		nextVA := g.curVA() + 5
		rel := int64(st.TargetVA) - int64(nextVA)
		if rel >= -0x80000000 && rel <= 0x7FFFFFFF {
			g.emit(0xE8)
			g.emitU32(uint32(int32(rel)))
		} else {
			// Push-safe indirect call without clobbering any arg reg:
			// We cannot clobber arg regs here, so materialize target BEFORE loading args.
			// Fallback: use R11 if not staged (Win64 R11 is volatile and never an arg reg).
			g.movImm64(x86.R11, st.TargetVA)
			g.emit(0x41, 0xFF, 0xD3) // call r11
		}
	}

	// Capture post-call register values into callSnap[callIdx][0..15] for ECallRet!
	for r := uint8(0); r < 16; r++ {
		if r == x86.RBP || r == x86.RSP {
			continue
		}
		g.storeMem64(x86.RBP, g.callRegDisp(callIdx, r), r)
	}
	return nil
}

// emitFramedExprToRAX evaluates any Expression DAG node into RAX (zero-extended to 64-bit
// for sub-64 widths), reading ERegIn from regSnap[r] and EStackIn(off) from [rbp + 8 + off].
func (g *x64Gen) emitFramedExprToRAX(id ExprID) error {
	if len(g.buf) > maxEmitCodeBytes {
		return fmt.Errorf("x64: emitted code exceeded %d bytes (deep shared DAG)", maxEmitCodeBytes)
	}
	if g.exprDepth >= maxEmitDepth {
		return fmt.Errorf("x64: expression depth exceeded %d", maxEmitDepth)
	}
	g.exprDepth++
	defer func() { g.exprDepth-- }()
	e := g.arena.Get(id)
	if e.Op == EInvalid {
		return fmt.Errorf("x64: invalid ExprID %d", id)
	}
	w := e.Width
	if w == 0 {
		w = 64
	}

	switch e.Op {
	case EConst:
		g.movImm64(x86.RAX, e.Imm&maskForWidth(w))
		return nil

	case ERegIn:
		if e.Aux >= 16 {
			return fmt.Errorf("x64: invalid ERegIn %d", e.Aux)
		}
		g.loadMem64(x86.RAX, x86.RBP, g.regSnapDisp(e.Aux))
		g.maskWidth(x86.RAX, w)
		return nil

	case EStackIn:
		// EStackIn(off) = value at [entry_RSP + off] = [rbp + 8 + off]
		off := int64(e.Imm) + 8
		if off >= -0x80000000 && off <= 0x7FFFFFFF {
			g.loadSizedMem(x86.RAX, x86.RBP, int32(off), w, x86.SegNone)
		} else {
			g.movImm64(x86.RAX, uint64(off))
			g.aluRR64(0x01, x86.RAX, x86.RBP)
			g.loadSizedMem(x86.RAX, x86.RAX, 0, w, x86.SegNone)
		}
		return nil

	case ECallRet:
		if e.Aux >= 16 {
			return fmt.Errorf("x64: invalid ECallRet reg %d", e.Aux)
		}
		g.loadMem64(x86.RAX, x86.RBP, g.callRegDisp(int32(e.Imm), e.Aux))
		g.maskWidth(x86.RAX, w)
		return nil

	case ENot:
		if err := g.emitFramedExprToRAX(e.A); err != nil {
			return err
		}
		g.emit(0x48, 0xF7, 0xD0) // not rax
		g.maskWidth(x86.RAX, w)
		return nil

	case ENeg:
		if err := g.emitFramedExprToRAX(e.A); err != nil {
			return err
		}
		g.emit(0x48, 0xF7, 0xD8) // neg rax
		g.maskWidth(x86.RAX, w)
		return nil

	case EZExt:
		if err := g.emitFramedExprToRAX(e.A); err != nil {
			return err
		}
		if ae := g.arena.Get(e.A); ae.Op != EInvalid && ae.Width != 0 {
			g.maskWidth(x86.RAX, ae.Width)
		}
		g.maskWidth(x86.RAX, w)
		return nil

	case ETrunc:
		if err := g.emitFramedExprToRAX(e.A); err != nil {
			return err
		}
		g.maskWidth(x86.RAX, w)
		return nil

	case ESExt:
		if err := g.emitFramedExprToRAX(e.A); err != nil {
			return err
		}
		srcW := uint8(64)
		if ae := g.arena.Get(e.A); ae.Op != EInvalid && ae.Width != 0 {
			srcW = ae.Width
		}
		g.signExtend(x86.RAX, srcW, w)
		return nil

	case ELoad:
		if err := g.emitFramedExprToRAX(e.A); err != nil {
			return err
		}
		g.loadSizedMem(x86.RAX, x86.RAX, 0, w, e.Aux)
		return nil

	case EAdd, ESub, EAnd, EOr, EXor, EMul, EIMul:
		be := g.arena.Get(e.B)
		if be.Op == EConst && int64(be.Imm) >= -0x80000000 && int64(be.Imm) <= 0x7FFFFFFF {
			if err := g.emitFramedExprToRAX(e.A); err != nil {
				return err
			}
			imm := int32(be.Imm)
			switch e.Op {
			case EAdd:
				g.aluImm64(0, x86.RAX, imm)
			case ESub:
				g.aluImm64(5, x86.RAX, imm)
			case EAnd:
				g.aluImm64(4, x86.RAX, imm)
			case EOr:
				g.aluImm64(1, x86.RAX, imm)
			case EXor:
				g.aluImm64(6, x86.RAX, imm)
			case EMul, EIMul:
				g.imulRImm64(x86.RAX, x86.RAX, imm)
			}
			g.maskWidth(x86.RAX, w)
			return nil
		}
		if err := g.emitFramedExprToRAX(e.A); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFramedExprToRAX(e.B); err != nil {
			return err
		}
		g.movRR64(x86.RCX, x86.RAX)
		g.popReg(x86.RAX)
		switch e.Op {
		case EAdd:
			g.aluRR64(0x01, x86.RAX, x86.RCX)
		case ESub:
			g.aluRR64(0x29, x86.RAX, x86.RCX)
		case EAnd:
			g.aluRR64(0x21, x86.RAX, x86.RCX)
		case EOr:
			g.aluRR64(0x09, x86.RAX, x86.RCX)
		case EXor:
			g.aluRR64(0x31, x86.RAX, x86.RCX)
		case EMul, EIMul:
			g.imulRR64(x86.RAX, x86.RCX)
		}
		g.maskWidth(x86.RAX, w)
		return nil

	case EUDiv, ESDiv:
		if err := g.emitFramedExprToRAX(e.A); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFramedExprToRAX(e.B); err != nil {
			return err
		}
		g.movRR64(x86.RCX, x86.RAX)
		g.popReg(x86.RAX)
		if e.Op == EUDiv {
			g.maskWidth(x86.RAX, w)
			g.maskWidth(x86.RCX, w)
			g.movImm64(x86.RDX, 0)
			if w == 64 {
				g.emit(0x48, 0xF7, 0xF1) // div rcx
			} else {
				g.emit(0xF7, 0xF1) // div ecx
			}
		} else {
			if w < 64 {
				g.signExtend(x86.RAX, w, 64)
				g.signExtend(x86.RCX, w, 64)
			}
			g.emit(0x48, 0x99)       // cqo
			g.emit(0x48, 0xF7, 0xF9) // idiv rcx
		}
		g.maskWidth(x86.RAX, w)
		return nil

	case EShl, EShr, ESar, ERol, ERor:
		var op uint8
		switch e.Op {
		case EShl:
			op = 4
		case EShr:
			op = 5
		case ESar:
			op = 7
		case ERol:
			op = 0
		case ERor:
			op = 1
		}
		be := g.arena.Get(e.B)
		if be.Op == EConst {
			if err := g.emitFramedExprToRAX(e.A); err != nil {
				return err
			}
			g.shiftByImm(op, w, x86.RAX, uint8(be.Imm&63))
			return nil
		}
		if err := g.emitFramedExprToRAX(e.A); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFramedExprToRAX(e.B); err != nil {
			return err
		}
		g.movRR64(x86.RCX, x86.RAX)
		g.popReg(x86.RAX)
		g.shiftByCL(op, w, x86.RAX)
		return nil

	case ECmp:
		if err := g.emitFramedExprToRAX(e.A); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFramedExprToRAX(e.B); err != nil {
			return err
		}
		g.movRR64(x86.RCX, x86.RAX)
		g.popReg(x86.RAX)
		cmpW := w
		if ae := g.arena.Get(e.A); ae.Op != EInvalid && ae.Width != 0 {
			cmpW = ae.Width
		}
		g.aluRRWidth(0x39, cmpW, x86.RAX, x86.RCX) // cmp A, B
		// setcc al; movzx eax, al
		g.emit(0x0F, 0x90+(e.Aux&0xF), 0xC0)
		g.emit(0x0F, 0xB6, 0xC0)
		return nil

	case ESelect:
		// ESelect(cond=A, trueVal=B, falseVal=C)
		if err := g.emitFramedExprToRAX(e.A); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFramedExprToRAX(e.B); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFramedExprToRAX(e.C); err != nil {
			return err
		}
		// RAX = falseVal, [rsp] = trueVal, [rsp+8] = cond
		g.popReg(x86.RCX) // RCX = trueVal
		g.popReg(x86.RDX) // RDX = cond
		// test rdx, rdx; cmovne rax, rcx
		g.emit(0x48, 0x85, 0xD2)
		g.emit(0x48, 0x0F, 0x45, 0xC1)
		g.maskWidth(x86.RAX, w)
		return nil

	default:
		return fmt.Errorf("x64: unsupported ExprOp %d", e.Op)
	}
}

func maskForWidth(w uint8) uint64 {
	switch w {
	case 8:
		return 0xFF
	case 16:
		return 0xFFFF
	case 32:
		return 0xFFFFFFFF
	default:
		return ^uint64(0)
	}
}
