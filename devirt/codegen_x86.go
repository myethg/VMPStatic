package devirt

import (
	"encoding/binary"
	"fmt"

	"github.com/notsnakesilent/VMPStatic/x86"
)

// CompileX86 compiles a complete, optimized 32-bit x86 IRFunc into
// position-aware native x86 machine code placed at baseVA.
//
// Calling-convention neutrality:
//   - Works identically for cdecl, stdcall, fastcall, thiscall, and Go x86 ABI:
//     EStackIn(off) reads [entry_esp + off] (return address at +0, stack arg0 at +4, etc.).
//   - Preserves caller callee-saved registers unless explicitly overwritten in OutRegs.
//   - Emits `ret` (0xC3) when StackPop == 0 and `ret imm16` (0xC2 imm16) for stdcall.
func CompileX86(fn *IRFunc, baseVA uint64) ([]byte, error) {
	if fn == nil || fn.Is64 {
		return nil, fmt.Errorf("CompileX86: invalid x86 IRFunc")
	}
	if len(fn.Blocks) == 0 {
		return nil, fmt.Errorf("CompileX86: empty CFG")
	}
	if fn.Arena == nil {
		return nil, fmt.Errorf("CompileX86: nil ExprArena")
	}
	cg := &x86Gen{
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

type x86Gen struct {
	fn        *IRFunc
	arena     *ExprArena
	baseVA    uint64
	buf       []byte
	blockOffs []int
	fixups    []rel32Fixup

	// Frame layout when useFrame == true (using EBP as anchor):
	//   [ebp + 0]            = saved caller EBP
	//   [ebp + 4]            = return address (= entry_ESP + 0)
	//   [ebp + 4 + off]      = entry_ESP + off  (stack arg0 = [ebp + 8], arg1 = [ebp + 12], ...)
	//   [ebp - regSnapOff - 4*r] = architectural reg snapshot r (0..7)
	//   [ebp - tmpRegOff  - 4*r] = staging area for parallel OutRegs
	//   [ebp - slotBaseOff - 4*s] = virtual temp slot s
	//   [ebp - callBaseOff - 4*(c*8+r)] = saved post-call regs for ECallRet
	useFrame     bool
	frameSize    int32
	regSnapOff   int32
	tmpRegOff    int32
	slotBaseOff  int32
	callBaseOff  int32
	maxSlots     int32
	maxCalls     int32
	hasCalls     bool
	entrySnapReg uint8
	liveOutMask  uint8
	exprDepth    int
}

func (g *x86Gen) emit(bs ...byte) { g.buf = append(g.buf, bs...) }

func (g *x86Gen) emitU16(v uint16) {
	var b [2]byte
	binary.LittleEndian.PutUint16(b[:], v)
	g.buf = append(g.buf, b[:]...)
}

func (g *x86Gen) emitU32(v uint32) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	g.buf = append(g.buf, b[:]...)
}

func (g *x86Gen) curVA() uint32 { return uint32(g.baseVA) + uint32(len(g.buf)) }

func (g *x86Gen) emitSegPrefix(seg uint8) {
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

func (g *x86Gen) emitModRMDisp(regField uint8, base uint8, disp int32) {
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

func (g *x86Gen) pushReg(r uint8) { g.emit(0x50 + (r & 7)) }
func (g *x86Gen) popReg(r uint8)  { g.emit(0x58 + (r & 7)) }

func (g *x86Gen) movRR32(dst, src uint8) {
	if dst == src {
		return
	}
	g.emit(0x89, 0xC0|((src&7)<<3)|(dst&7))
}

func (g *x86Gen) movImm32(dst uint8, val uint32) {
	if val == 0 {
		g.emit(0x31, 0xC0|((dst&7)<<3)|(dst&7))
		return
	}
	g.emit(0xB8 + (dst & 7))
	g.emitU32(val)
}

func (g *x86Gen) loadMem32(dst, base uint8, disp int32) {
	g.emit(0x8B)
	g.emitModRMDisp(dst, base, disp)
}

func (g *x86Gen) storeMem32(base uint8, disp int32, src uint8) {
	g.emit(0x89)
	g.emitModRMDisp(src, base, disp)
}

func (g *x86Gen) loadSizedMem(dst, addrReg uint8, disp int32, width, seg uint8) {
	g.emitSegPrefix(seg)
	switch width {
	case 8:
		g.emit(0x0F, 0xB6)
		g.emitModRMDisp(dst, addrReg, disp)
	case 16:
		g.emit(0x0F, 0xB7)
		g.emitModRMDisp(dst, addrReg, disp)
	default:
		g.emit(0x8B)
		g.emitModRMDisp(dst, addrReg, disp)
	}
}

func (g *x86Gen) storeSizedMem(addrReg uint8, disp int32, valReg uint8, width, seg uint8) {
	g.emitSegPrefix(seg)
	switch width {
	case 8:
		// Note: in 32-bit x86 only AL/CL/DL/BL (0..3) are byte-addressable; caller guarantees valReg in {EAX,ECX,EDX,EBX}.
		g.emit(0x88)
		g.emitModRMDisp(valReg, addrReg, disp)
	case 16:
		g.emit(0x66, 0x89)
		g.emitModRMDisp(valReg, addrReg, disp)
	default:
		g.emit(0x89)
		g.emitModRMDisp(valReg, addrReg, disp)
	}
}

func (g *x86Gen) maskWidth(reg uint8, width uint8) {
	switch width {
	case 8:
		// and reg, 0xFF (works for all 8 GPRs, unlike movzx r32, r8 which fails on ESI/EDI!)
		g.emit(0x81, 0xE0|(reg&7))
		g.emitU32(0xFF)
	case 16:
		g.emit(0x0F, 0xB7, 0xC0|((reg&7)<<3)|(reg&7))
	}
}

func (g *x86Gen) signExtend(reg uint8, srcBits, dstBits uint8) {
	if srcBits >= dstBits {
		g.maskWidth(reg, dstBits)
		return
	}
	switch srcBits {
	case 8:
		if reg <= 3 {
			g.emit(0x0F, 0xBE, 0xC0|((reg&7)<<3)|(reg&7))
		} else {
			// shl reg, 24; sar reg, 24
			g.emit(0xC1, 0xE0|(reg&7), 24)
			g.emit(0xC1, 0xF8|(reg&7), 24)
		}
	case 16:
		g.emit(0x0F, 0xBF, 0xC0|((reg&7)<<3)|(reg&7))
	}
	if dstBits < 32 {
		g.maskWidth(reg, dstBits)
	}
}

func (g *x86Gen) aluRR32(opcode byte, dst, src uint8) {
	g.emit(opcode, 0xC0|((src&7)<<3)|(dst&7))
}

func (g *x86Gen) aluRRWidth(opcode byte, width uint8, dst, src uint8) {
	switch width {
	case 8:
		// Mask both to 8-bit or use 8-bit opcode when regs <= 3
		if dst <= 3 && src <= 3 {
			g.emit(opcode-1, 0xC0|((src&7)<<3)|(dst&7))
		} else {
			g.aluRR32(opcode, dst, src)
		}
	case 16:
		g.emit(0x66, opcode, 0xC0|((src&7)<<3)|(dst&7))
	default:
		g.aluRR32(opcode, dst, src)
	}
}

func (g *x86Gen) aluImm32(regOp uint8, dst uint8, imm int32) {
	if imm >= -128 && imm <= 127 {
		g.emit(0x83, 0xC0|((regOp&7)<<3)|(dst&7), byte(int8(imm)))
		return
	}
	g.emit(0x81, 0xC0|((regOp&7)<<3)|(dst&7))
	g.emitU32(uint32(imm))
}

func (g *x86Gen) shiftByCL(regOp uint8, width uint8, dst uint8) {
	switch width {
	case 8:
		if dst <= 3 {
			g.emit(0xD2, 0xC0|((regOp&7)<<3)|(dst&7))
			g.maskWidth(dst, 8)
		} else {
			g.emit(0xD3, 0xC0|((regOp&7)<<3)|(dst&7))
			g.maskWidth(dst, 8)
		}
	case 16:
		g.emit(0x66, 0xD3, 0xC0|((regOp&7)<<3)|(dst&7))
		g.maskWidth(dst, 16)
	default:
		g.emit(0xD3, 0xC0|((regOp&7)<<3)|(dst&7))
	}
}

func (g *x86Gen) shiftByImm(regOp uint8, width uint8, dst uint8, amt uint8) {
	if amt == 0 {
		g.maskWidth(dst, width)
		return
	}
	switch width {
	case 8:
		if dst <= 3 {
			g.emit(0xC0, 0xC0|((regOp&7)<<3)|(dst&7), amt)
		} else {
			g.emit(0xC1, 0xC0|((regOp&7)<<3)|(dst&7), amt)
		}
		g.maskWidth(dst, 8)
	case 16:
		g.emit(0x66, 0xC1, 0xC0|((regOp&7)<<3)|(dst&7), amt)
		g.maskWidth(dst, 16)
	default:
		g.emit(0xC1, 0xC0|((regOp&7)<<3)|(dst&7), amt)
	}
}

func (g *x86Gen) imulRR32(dst, src uint8) {
	g.emit(0x0F, 0xAF, 0xC0|((dst&7)<<3)|(src&7))
}

func (g *x86Gen) imulRImm32(dst, src uint8, imm int32) {
	if imm >= -128 && imm <= 127 {
		g.emit(0x6B, 0xC0|((dst&7)<<3)|(src&7), byte(int8(imm)))
	} else {
		g.emit(0x69, 0xC0|((dst&7)<<3)|(src&7))
		g.emitU32(uint32(imm))
	}
}

func (g *x86Gen) emitJmpBB(bb int) {
	g.emit(0xE9)
	patchOff := len(g.buf)
	g.emitU32(0)
	g.fixups = append(g.fixups, rel32Fixup{patchOff: patchOff, nextOff: len(g.buf), targetBB: bb})
}

func (g *x86Gen) emitJccBB(cc uint8, bb int) {
	g.emit(0x0F, 0x80+(cc&0xF))
	patchOff := len(g.buf)
	g.emitU32(0)
	g.fixups = append(g.fixups, rel32Fixup{patchOff: patchOff, nextOff: len(g.buf), targetBB: bb})
}

func (g *x86Gen) emitRet(stackPop uint16) {
	if stackPop == 0 {
		g.emit(0xC3)
	} else {
		g.emit(0xC2)
		g.emitU16(stackPop)
	}
}

func (g *x86Gen) patchFixups() error {
	for _, f := range g.fixups {
		if f.targetBB < 0 || f.targetBB >= len(g.blockOffs) || g.blockOffs[f.targetBB] < 0 {
			return fmt.Errorf("x86 codegen: invalid branch target BB %d", f.targetBB)
		}
		rel := int32(g.blockOffs[f.targetBB]) - int32(f.nextOff)
		binary.LittleEndian.PutUint32(g.buf[f.patchOff:], uint32(rel))
	}
	return nil
}

// --- High-level 32-bit x86 IR compiler ---

func (g *x86Gen) compile() ([]byte, error) {
	g.analyze()

	if !g.useFrame {
		if err := g.compileFastSingleBlock(); err != nil {
			g.buf = g.buf[:0]
			g.fixups = g.fixups[:0]
			g.useFrame = true
		} else {
			return g.buf, nil
		}
	}

	return g.compileFramed()
}

func (g *x86Gen) analyze() {
	var maxSlot int32 = -1
	var maxCalls int32
	var entryMask uint8
	var outMask uint8
	hasStore := false
	hasCall := false
	hasDivOrShiftReg := false

	seen := make(map[ExprID]bool)
	var walkExpr func(ExprID)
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
			if e.Aux < 8 {
				entryMask |= 1 << e.Aux
			}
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
		for r := 0; r < 8; r++ {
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

	// Compact zero-frame fast path for pure single-block x86 functions returning in EAX
	// (e.g. cdecl/stdcall `func_arith` in 16_virt_only_nasm_x86.exe reading [esp+4], [esp+8], [esp+12]).
	// Only uses caller-saved scratch EAX/ECX/EDX, tracking stack push depth so EStackIn(off)
	// always reads [esp + off + pushDepth]!
	if len(g.fn.Blocks) == 1 && g.fn.Blocks[0] != nil && g.fn.Blocks[0].Term == TermRet &&
		!hasCall && !hasStore && g.maxSlots == 0 && !hasDivOrShiftReg &&
		len(g.fn.Blocks[0].Stmts) == 0 && (outMask & ^uint8(1<<x86.RAX)) == 0 &&
		(entryMask&(1<<x86.RCX|1<<x86.RDX|1<<x86.RSP)) == 0 {
		g.useFrame = false
		return
	}
	g.useFrame = true
}

func (g *x86Gen) compileFastSingleBlock() error {
	bb := g.fn.Blocks[0]
	retExpr := bb.OutRegs[x86.RAX]
	if retExpr != ExprInvalid {
		if err := g.emitFastExprToEAX(retExpr, 0); err != nil {
			return err
		}
	}
	g.emitRet(bb.StackPop)
	return nil
}

func (g *x86Gen) emitFastExprToEAX(id ExprID, espDelta int32) error {
	if len(g.buf) > maxEmitCodeBytes {
		return fmt.Errorf("x86 fast: emitted code exceeded %d bytes (deep shared DAG)", maxEmitCodeBytes)
	}
	if g.exprDepth >= maxEmitDepth {
		return fmt.Errorf("x86 fast: expression depth exceeded %d", maxEmitDepth)
	}
	g.exprDepth++
	defer func() { g.exprDepth-- }()
	e := g.arena.Get(id)
	if e.Op == EInvalid {
		return fmt.Errorf("x86 fast: invalid expr %d", id)
	}
	w := e.Width
	if w == 0 || w > 32 {
		w = 32
	}
	switch e.Op {
	case EConst:
		g.movImm32(x86.RAX, uint32(e.Imm&maskForWidth(w)))
		return nil
	case ERegIn:
		if e.Aux >= 8 {
			return fmt.Errorf("x86 fast: bad reg %d", e.Aux)
		}
		g.movRR32(x86.RAX, e.Aux)
		g.maskWidth(x86.RAX, w)
		return nil
	case EStackIn:
		off := int32(e.Imm) + espDelta
		g.loadSizedMem(x86.RAX, x86.RSP, off, w, x86.SegNone)
		return nil
	case ENot:
		if err := g.emitFastExprToEAX(e.A, espDelta); err != nil {
			return err
		}
		g.emit(0xF7, 0xD0) // not eax
		g.maskWidth(x86.RAX, w)
		return nil
	case ENeg:
		if err := g.emitFastExprToEAX(e.A, espDelta); err != nil {
			return err
		}
		g.emit(0xF7, 0xD8) // neg eax
		g.maskWidth(x86.RAX, w)
		return nil
	case EZExt:
		if err := g.emitFastExprToEAX(e.A, espDelta); err != nil {
			return err
		}
		if ae := g.arena.Get(e.A); ae.Op != EInvalid && ae.Width != 0 {
			g.maskWidth(x86.RAX, ae.Width)
		}
		g.maskWidth(x86.RAX, w)
		return nil
	case ETrunc:
		if err := g.emitFastExprToEAX(e.A, espDelta); err != nil {
			return err
		}
		g.maskWidth(x86.RAX, w)
		return nil
	case ESExt:
		if err := g.emitFastExprToEAX(e.A, espDelta); err != nil {
			return err
		}
		srcW := uint8(32)
		if ae := g.arena.Get(e.A); ae.Op != EInvalid && ae.Width != 0 {
			srcW = ae.Width
		}
		g.signExtend(x86.RAX, srcW, w)
		return nil
	case ELoad:
		if err := g.emitFastExprToEAX(e.A, espDelta); err != nil {
			return err
		}
		g.loadSizedMem(x86.RAX, x86.RAX, 0, w, e.Aux)
		return nil
	case EAdd, ESub, EAnd, EOr, EXor, EMul, EIMul:
		be := g.arena.Get(e.B)
		if be.Op == EConst {
			if err := g.emitFastExprToEAX(e.A, espDelta); err != nil {
				return err
			}
			imm := int32(uint32(be.Imm))
			switch e.Op {
			case EAdd:
				g.aluImm32(0, x86.RAX, imm)
			case ESub:
				g.aluImm32(5, x86.RAX, imm)
			case EAnd:
				g.aluImm32(4, x86.RAX, imm)
			case EOr:
				g.aluImm32(1, x86.RAX, imm)
			case EXor:
				g.aluImm32(6, x86.RAX, imm)
			case EMul, EIMul:
				g.imulRImm32(x86.RAX, x86.RAX, imm)
			}
			g.maskWidth(x86.RAX, w)
			return nil
		}
		if err := g.emitFastExprToEAX(e.A, espDelta); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFastExprToEAX(e.B, espDelta+4); err != nil {
			return err
		}
		g.movRR32(x86.RCX, x86.RAX)
		g.popReg(x86.RAX)
		switch e.Op {
		case EAdd:
			g.aluRR32(0x01, x86.RAX, x86.RCX)
		case ESub:
			g.aluRR32(0x29, x86.RAX, x86.RCX)
		case EAnd:
			g.aluRR32(0x21, x86.RAX, x86.RCX)
		case EOr:
			g.aluRR32(0x09, x86.RAX, x86.RCX)
		case EXor:
			g.aluRR32(0x31, x86.RAX, x86.RCX)
		case EMul, EIMul:
			g.imulRR32(x86.RAX, x86.RCX)
		}
		g.maskWidth(x86.RAX, w)
		return nil
	case EShl, EShr, ESar, ERol, ERor:
		be := g.arena.Get(e.B)
		if be.Op != EConst {
			return fmt.Errorf("x86 fast: non-const shift")
		}
		if err := g.emitFastExprToEAX(e.A, espDelta); err != nil {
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
		g.shiftByImm(op, w, x86.RAX, uint8(be.Imm&31))
		return nil
	default:
		return fmt.Errorf("x86 fast: fallback for op %d", e.Op)
	}
}

func (g *x86Gen) compileFramed() ([]byte, error) {
	// Frame layout below EBP:
	//   [ebp + 0]            = caller's original EBP
	//   [ebp + 4]            = return address (entry_ESP + 0)
	//   [ebp + 4 + off]      = [entry_ESP + off]  (arg0 = [ebp+8], arg1 = [ebp+12], ...)
	//   [ebp - 4]  .. [ebp - 32]  : regSnap[0..7] (8 * 4 = 32 bytes)
	//   [ebp - 36] .. [ebp - 64]  : tmpReg[0..7]  (8 * 4 = 32 bytes)
	//   [ebp - 68] ..             : virtual slots (maxSlots * 4)
	//   ...                       : call return snapshots (maxCalls * 8 * 4)
	g.regSnapOff = 4
	g.tmpRegOff = g.regSnapOff + 8*4
	g.slotBaseOff = g.tmpRegOff + 8*4
	g.callBaseOff = g.slotBaseOff + g.maxSlots*4
	total := g.callBaseOff + g.maxCalls*8*4
	if total%16 != 0 {
		total += 16 - (total % 16)
	}
	g.frameSize = total

	// Prologue: push ebp; mov ebp, esp; sub esp, frameSize
	g.pushReg(x86.RBP)
	g.movRR32(x86.RBP, x86.RSP)
	g.aluImm32(5, x86.RSP, g.frameSize)
	g.emitSaveRegsToSnap(true)

	for bi, bb := range g.fn.Blocks {
		g.blockOffs[bi] = len(g.buf)
		if bb == nil {
			g.emitFramedEpilogue(0)
			continue
		}
		if bi > 0 {
			g.emitSaveRegsToSnap(false)
		}
		if err := g.emitFramedBlock(bi, bb); err != nil {
			return nil, fmt.Errorf("x86 block %d: %w", bi, err)
		}
	}

	if err := g.patchFixups(); err != nil {
		return nil, err
	}
	return g.buf, nil
}

func (g *x86Gen) regSnapDisp(r uint8) int32 { return -(g.regSnapOff + int32(r)*4) }
func (g *x86Gen) tmpRegDisp(r uint8) int32  { return -(g.tmpRegOff + int32(r)*4) }
func (g *x86Gen) slotDisp(slot int32) int32 { return -(g.slotBaseOff + slot*4) }
func (g *x86Gen) callRegDisp(callIdx int32, r uint8) int32 {
	return -(g.callBaseOff + (callIdx*8+int32(r))*4)
}

func (g *x86Gen) emitSaveRegsToSnap(isFuncEntry bool) {
	for r := uint8(0); r < 8; r++ {
		if r == x86.RBP || r == x86.RSP {
			continue
		}
		g.storeMem32(x86.RBP, g.regSnapDisp(r), r)
	}
	if isFuncEntry {
		// Logical EBP = [ebp + 0]
		g.loadMem32(x86.RAX, x86.RBP, 0)
		g.storeMem32(x86.RBP, g.regSnapDisp(x86.RBP), x86.RAX)
		// Logical ESP = entry_ESP = ebp + 4 (lea eax, [ebp + 4])
		g.emit(0x8D, 0x45, 0x04)
		g.storeMem32(x86.RBP, g.regSnapDisp(x86.RSP), x86.RAX)
	}
}

func (g *x86Gen) emitFramedBlock(bi int, bb *IRBlock) error {
	callIdx := int32(0)
	callArgRegs := make(map[uint8]bool)

	for _, st := range bb.Stmts {
		switch st.Kind {
		case StmtAssign:
			if err := g.emitFramedExprToEAX(st.Val); err != nil {
				return err
			}
			if st.DstSlot >= 0 {
				g.storeMem32(x86.RBP, g.slotDisp(int32(st.DstSlot)), x86.RAX)
			} else if st.DstReg < 8 {
				g.storeMem32(x86.RBP, g.tmpRegDisp(st.DstReg), x86.RAX)
				callArgRegs[st.DstReg] = true
			}

		case StmtStore:
			if err := g.emitFramedExprToEAX(st.Addr); err != nil {
				return err
			}
			g.pushReg(x86.RAX)
			if err := g.emitFramedExprToEAX(st.Val); err != nil {
				return err
			}
			g.popReg(x86.RDX) // EDX = addr, EAX = val (AL is valid for 8-bit store!)
			w := st.Width
			if w == 0 || w > 32 {
				w = 32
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

	var modifiedRegs []uint8
	for r := uint8(0); r < 8; r++ {
		if bb.OutRegs[r] == ExprInvalid {
			continue
		}
		if err := g.emitFramedExprToEAX(bb.OutRegs[r]); err != nil {
			return err
		}
		g.storeMem32(x86.RBP, g.tmpRegDisp(r), x86.RAX)
		modifiedRegs = append(modifiedRegs, r)
	}

	var condFused bool
	var fusedCC uint8
	if bb.Term == TermBr {
		ce := g.arena.Get(bb.Cond)
		if ce.Op == ECmp {
			if err := g.emitFramedExprToEAX(ce.A); err != nil {
				return err
			}
			g.pushReg(x86.RAX)
			if err := g.emitFramedExprToEAX(ce.B); err != nil {
				return err
			}
			g.movRR32(x86.RCX, x86.RAX)
			g.popReg(x86.RAX)
			cmpW := ce.Width
			if ae := g.arena.Get(ce.A); ae.Op != EInvalid && ae.Width != 0 {
				cmpW = ae.Width
			}
			if cmpW == 0 || cmpW > 32 {
				cmpW = 32
			}
			g.aluRRWidth(0x39, cmpW, x86.RAX, x86.RCX) // cmp A, B
			condFused = true
			fusedCC = ce.Aux & 0xF
		} else {
			if err := g.emitFramedExprToEAX(bb.Cond); err != nil {
				return err
			}
			g.emit(0x85, 0xC0) // test eax, eax
			condFused = true
			fusedCC = x86.CC_NE
		}
	}

	// Commit OutRegs using only MOVs so EFLAGS stays intact for fused Jcc!
	modifiedSet := uint8(0)
	for _, r := range modifiedRegs {
		modifiedSet |= 1 << r
	}
	if (modifiedSet & (1 << x86.RBP)) != 0 {
		g.loadMem32(x86.RAX, x86.RBP, g.tmpRegDisp(x86.RBP))
		g.storeMem32(x86.RBP, g.regSnapDisp(x86.RBP), x86.RAX)
	}
	if (modifiedSet & (1 << x86.RSP)) != 0 {
		g.loadMem32(x86.RAX, x86.RBP, g.tmpRegDisp(x86.RSP))
		g.storeMem32(x86.RBP, g.regSnapDisp(x86.RSP), x86.RAX)
	}
	for r := uint8(0); r < 8; r++ {
		if r == x86.RBP || r == x86.RSP {
			continue
		}
		if (modifiedSet & (1 << r)) != 0 {
			g.loadMem32(r, x86.RBP, g.tmpRegDisp(r))
		} else {
			g.loadMem32(r, x86.RBP, g.regSnapDisp(r))
		}
	}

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
		return fmt.Errorf("x86 codegen: indirect jump terminator unsupported for patching")
	default:
		g.emitFramedEpilogue(bb.StackPop)
	}
	return nil
}

func (g *x86Gen) emitFramedEpilogue(stackPop uint16) {
	if (g.liveOutMask & (1 << x86.RBP)) != 0 {
		g.movRR32(x86.RSP, x86.RBP)
		g.loadMem32(x86.RBP, x86.RBP, g.regSnapDisp(x86.RBP))
		g.emit(0x8D, 0x64, 0x24, 0x04) // lea esp, [esp + 4]
		g.emitRet(stackPop)
		return
	}
	g.movRR32(x86.RSP, x86.RBP)
	g.popReg(x86.RBP)
	g.emitRet(stackPop)
}

func (g *x86Gen) emitFramedCall(st IRStmt, callIdx int32, stagedArgs map[uint8]bool) error {
	hasIndTarget := false
	if st.TargetVA == 0 {
		if st.Addr != ExprInvalid {
			if err := g.emitFramedExprToEAX(st.Addr); err != nil {
				return err
			}
			g.loadMem32(x86.RAX, x86.RAX, 0)
			hasIndTarget = true
		} else if st.Val != ExprInvalid {
			if err := g.emitFramedExprToEAX(st.Val); err != nil {
				return err
			}
			hasIndTarget = true
		} else {
			return fmt.Errorf("x86 StmtCall: missing target")
		}
		g.storeMem32(x86.RBP, g.tmpRegDisp(x86.RSP), x86.RAX)
	}

	for r := uint8(0); r < 8; r++ {
		if r == x86.RBP || r == x86.RSP {
			continue
		}
		if stagedArgs[r] {
			g.loadMem32(r, x86.RBP, g.tmpRegDisp(r))
		} else {
			g.loadMem32(r, x86.RBP, g.regSnapDisp(r))
		}
	}

	if hasIndTarget {
		// call dword ptr [ebp + tmpRegDisp(RSP)]
		g.emit(0xFF)
		g.emitModRMDisp(2, x86.RBP, g.tmpRegDisp(x86.RSP))
	} else {
		nextVA := g.curVA() + 5
		rel := int32(uint32(st.TargetVA) - nextVA)
		g.emit(0xE8)
		g.emitU32(uint32(rel))
	}

	for r := uint8(0); r < 8; r++ {
		if r == x86.RBP || r == x86.RSP {
			continue
		}
		g.storeMem32(x86.RBP, g.callRegDisp(callIdx, r), r)
	}
	return nil
}

func (g *x86Gen) emitFramedExprToEAX(id ExprID) error {
	if len(g.buf) > maxEmitCodeBytes {
		return fmt.Errorf("x86: emitted code exceeded %d bytes (deep shared DAG)", maxEmitCodeBytes)
	}
	if g.exprDepth >= maxEmitDepth {
		return fmt.Errorf("x86: expression depth exceeded %d", maxEmitDepth)
	}
	g.exprDepth++
	defer func() { g.exprDepth-- }()
	e := g.arena.Get(id)
	if e.Op == EInvalid {
		return fmt.Errorf("x86: invalid ExprID %d", id)
	}
	w := e.Width
	if w == 0 || w > 32 {
		w = 32
	}

	switch e.Op {
	case EConst:
		g.movImm32(x86.RAX, uint32(e.Imm&maskForWidth(w)))
		return nil

	case ERegIn:
		if e.Aux >= 8 {
			return fmt.Errorf("x86: invalid ERegIn %d", e.Aux)
		}
		g.loadMem32(x86.RAX, x86.RBP, g.regSnapDisp(e.Aux))
		g.maskWidth(x86.RAX, w)
		return nil

	case EStackIn:
		// [entry_ESP + off] = [ebp + 4 + off]
		off := int32(e.Imm) + 4
		g.loadSizedMem(x86.RAX, x86.RBP, off, w, x86.SegNone)
		return nil

	case ECallRet:
		if e.Aux >= 8 {
			return fmt.Errorf("x86: invalid ECallRet reg %d", e.Aux)
		}
		g.loadMem32(x86.RAX, x86.RBP, g.callRegDisp(int32(e.Imm), e.Aux))
		g.maskWidth(x86.RAX, w)
		return nil

	case ENot:
		if err := g.emitFramedExprToEAX(e.A); err != nil {
			return err
		}
		g.emit(0xF7, 0xD0)
		g.maskWidth(x86.RAX, w)
		return nil

	case ENeg:
		if err := g.emitFramedExprToEAX(e.A); err != nil {
			return err
		}
		g.emit(0xF7, 0xD8)
		g.maskWidth(x86.RAX, w)
		return nil

	case EZExt:
		if err := g.emitFramedExprToEAX(e.A); err != nil {
			return err
		}
		if ae := g.arena.Get(e.A); ae.Op != EInvalid && ae.Width != 0 {
			g.maskWidth(x86.RAX, ae.Width)
		}
		g.maskWidth(x86.RAX, w)
		return nil

	case ETrunc:
		if err := g.emitFramedExprToEAX(e.A); err != nil {
			return err
		}
		g.maskWidth(x86.RAX, w)
		return nil

	case ESExt:
		if err := g.emitFramedExprToEAX(e.A); err != nil {
			return err
		}
		srcW := uint8(32)
		if ae := g.arena.Get(e.A); ae.Op != EInvalid && ae.Width != 0 {
			srcW = ae.Width
		}
		g.signExtend(x86.RAX, srcW, w)
		return nil

	case ELoad:
		if err := g.emitFramedExprToEAX(e.A); err != nil {
			return err
		}
		g.loadSizedMem(x86.RAX, x86.RAX, 0, w, e.Aux)
		return nil

	case EAdd, ESub, EAnd, EOr, EXor, EMul, EIMul:
		be := g.arena.Get(e.B)
		if be.Op == EConst {
			if err := g.emitFramedExprToEAX(e.A); err != nil {
				return err
			}
			imm := int32(uint32(be.Imm))
			switch e.Op {
			case EAdd:
				g.aluImm32(0, x86.RAX, imm)
			case ESub:
				g.aluImm32(5, x86.RAX, imm)
			case EAnd:
				g.aluImm32(4, x86.RAX, imm)
			case EOr:
				g.aluImm32(1, x86.RAX, imm)
			case EXor:
				g.aluImm32(6, x86.RAX, imm)
			case EMul, EIMul:
				g.imulRImm32(x86.RAX, x86.RAX, imm)
			}
			g.maskWidth(x86.RAX, w)
			return nil
		}
		if err := g.emitFramedExprToEAX(e.A); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFramedExprToEAX(e.B); err != nil {
			return err
		}
		g.movRR32(x86.RCX, x86.RAX)
		g.popReg(x86.RAX)
		switch e.Op {
		case EAdd:
			g.aluRR32(0x01, x86.RAX, x86.RCX)
		case ESub:
			g.aluRR32(0x29, x86.RAX, x86.RCX)
		case EAnd:
			g.aluRR32(0x21, x86.RAX, x86.RCX)
		case EOr:
			g.aluRR32(0x09, x86.RAX, x86.RCX)
		case EXor:
			g.aluRR32(0x31, x86.RAX, x86.RCX)
		case EMul, EIMul:
			g.imulRR32(x86.RAX, x86.RCX)
		}
		g.maskWidth(x86.RAX, w)
		return nil

	case EUDiv, ESDiv:
		if err := g.emitFramedExprToEAX(e.A); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFramedExprToEAX(e.B); err != nil {
			return err
		}
		g.movRR32(x86.RCX, x86.RAX)
		g.popReg(x86.RAX)
		if e.Op == EUDiv {
			g.maskWidth(x86.RAX, w)
			g.maskWidth(x86.RCX, w)
			g.movImm32(x86.RDX, 0)
			g.emit(0xF7, 0xF1) // div ecx
		} else {
			if w < 32 {
				g.signExtend(x86.RAX, w, 32)
				g.signExtend(x86.RCX, w, 32)
			}
			g.emit(0x99)       // cdq
			g.emit(0xF7, 0xF9) // idiv ecx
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
			if err := g.emitFramedExprToEAX(e.A); err != nil {
				return err
			}
			g.shiftByImm(op, w, x86.RAX, uint8(be.Imm&31))
			return nil
		}
		if err := g.emitFramedExprToEAX(e.A); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFramedExprToEAX(e.B); err != nil {
			return err
		}
		g.movRR32(x86.RCX, x86.RAX)
		g.popReg(x86.RAX)
		g.shiftByCL(op, w, x86.RAX)
		return nil

	case ECmp:
		if err := g.emitFramedExprToEAX(e.A); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFramedExprToEAX(e.B); err != nil {
			return err
		}
		g.movRR32(x86.RCX, x86.RAX)
		g.popReg(x86.RAX)
		cmpW := w
		if ae := g.arena.Get(e.A); ae.Op != EInvalid && ae.Width != 0 {
			cmpW = ae.Width
		}
		g.aluRRWidth(0x39, cmpW, x86.RAX, x86.RCX)
		g.emit(0x0F, 0x90+(e.Aux&0xF), 0xC0) // setcc al
		g.emit(0x0F, 0xB6, 0xC0)             // movzx eax, al
		return nil

	case ESelect:
		if err := g.emitFramedExprToEAX(e.A); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFramedExprToEAX(e.B); err != nil {
			return err
		}
		g.pushReg(x86.RAX)
		if err := g.emitFramedExprToEAX(e.C); err != nil {
			return err
		}
		g.popReg(x86.RCX) // trueVal
		g.popReg(x86.RDX) // cond
		// test edx, edx; cmovne eax, ecx
		g.emit(0x85, 0xD2)
		g.emit(0x0F, 0x45, 0xC1)
		g.maskWidth(x86.RAX, w)
		return nil

	default:
		return fmt.Errorf("x86: unsupported ExprOp %d", e.Op)
	}
}
