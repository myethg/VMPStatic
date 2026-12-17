package devirt

import (
	"encoding/binary"
	"fmt"
	"math/bits"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/x86"
)

// VMContextRoles captures the dynamically inferred VM architectural registers
// and stack geometry for a virtualized or Ultra function.
type VMContextRoles struct {
	Valid       bool
	HBaseReg    int     // architectural register equal to handler entry PC at dispatch
	VIPReg      int     // bytecode stream pointer register (-1 if unknown)
	VSPReg      int     // virtual stack pointer register (-1 if unknown)
	KeyReg      int     // rolling decryption key register (-1 if unknown)
	Backward    bool    // true if VIP advances downward
	StackBase   uint64  // base VA of flat stack slice
	InitSP      uint64  // function-entry native RSP/ESP (holds RetSentinel)
	RetSentinel uint64  // synthetic return address marking function exit
	VMStackLo   uint64  // lower bound of internal VM scratch stack (VMContext + VSP region)
	VMStackHi   uint64  // upper bound of internal VM scratch stack (< InitSP)
	CtxBase     uint64  // native RSP/ESP once VMContext is allocated
	SlotToReg   map[int64]uint8 // offset from CtxBase -> native GPR pushed at vm_entry
}

// BlockExitKind describes how a single lifted basic block terminated.
type BlockExitKind uint8

const (
	ExitUnknown BlockExitKind = iota
	ExitRet                   // clean function return (PC == RetSentinel)
	ExitJmp                   // unconditional transfer to TrueKey / TrueState
	ExitCondBr                // symbolic conditional branch (Cond ? TrueState : FalseState)
	ExitCall                  // external/native CALL (CallInfo + post-call TrueState)
	ExitIndirect              // unresolved symbolic indirect jump
	ExitStepLimit             // hit maxSteps safety budget
	ExitError                 // decode/execution fault
)

// CallSiteInfo describes an external or internal native CALL reached during lifting.
type CallSiteInfo struct {
	TargetVA     uint64
	IndirectAddr ExprID
	IndirectVal  ExprID
	ReturnPC     uint64
	ReturnIsVM   bool
	CallIdx      uint32
}

// SymVal pairs a concrete 64-bit runtime value with its arena-interned symbolic ExprID.
type SymVal struct {
	Conc uint64
	Sym  ExprID
}

// symFlagState tracks lazy symbolic flag provenance from the last flag-defining op
// so native branches (`jcc`/`cmovcc`/`setcc`) and VMP flag-push (`pushfq`) produce
// clean `ECmp` expressions instead of opaque bit-level flag noise.
type symFlagState struct {
	valid   bool
	isSub   bool // true for CMP/SUB, false for TEST/AND/logic/INC/DEC/ADD
	isLogic bool // true for TEST/AND/OR/XOR (CF=0, OF=0, result=A&B or res)
	width   uint8
	lhs     ExprID
	rhs     ExprID
	res     ExprID
	cfSym   ExprID // explicit symbolic carry/borrow if known (0/1)
}

type symMemEntry struct {
	sz  uint8
	sym ExprID
}

// ExecState is a fast, clonable dual-lane (concrete + symbolic) execution state
// operating over a read-only pe.Image, flat stack slice, and symbolic overlay.
type ExecState struct {
	Img      *pe.Image
	VMPInfo  pe.VMPSectionInfo
	VMPSet   map[int]bool
	Cand     CandidateFunc
	Is64     bool
	WordBits uint8
	WordSize uint8

	Arena    *ExprArena
	Cache    *LUTCache
	DecCache *x86.DecodeCache

	PC    uint64
	Regs  [16]SymVal
	Flags uint64
	SymF  symFlagState
	XMM   [16][2]uint64

	// Flat stack slice + sparse overlay for non-stack writes (caller memory / globals).
	StackBase uint64
	StackMem  []byte
	ExtraMem  map[uint64]byte

	// Symbolic memory shadow keyed by concrete VA.
	SymMem map[uint64]symMemEntry

	// Scratch data region mapped for pointer-like register inputs during concrete tracing.
	ArgBufBase uint64
	ArgBufSize uint64

	// VM architecture metadata (populated for Virt/Ultra).
	Roles VMContextRoles
	InVM  bool // true once inside VMP bytecode dispatch loop

	// Per-block statement & counter accumulators.
	Stmts         []IRStmt
	CallCount     uint32
	HandlerCount  int
	LUTSynthCount int
	TotalSteps    int

	// Internal tracking of concrete memory accesses inside the current VM handler.
	handlerActive      bool
	handlerStartPC     uint64
	handlerStartRegs   [16]uint64
	handlerStartFl     uint64
	handlerStartVSP    uint64
	handlerSnapStack   []byte
	handlerSnapExtra   map[uint64]byte
	handlerSnapSym     map[uint64]symMemEntry // pre-handler VM-stack symbolic slots
	handlerReads       []handlerMemAccess
	handlerWrites      []handlerMemAccess
	handlerReadSeen    map[uint64]uint8
	handlerWriteSeen   map[uint64]uint8
	handlerSteps       int
	handlerTableVA     uint64
	handlerSymTableHit bool
	handlerLoopBack    int
	inLUTSynthesis     bool

	// StopAtKey optionally instructs TraceBlock to terminate an unconditional vJmp
	// only when hitting a previously discovered block key (loop header / join point).
	// If nil, TraceBlock only emits ExitJmp when a VIP repeats within the same trace.
	StopAtKey func(vip, handlerPC uint64) bool

	// Also map VMP 3.12 vJmp boundary VSP-stack frames cleanly:
	// At EVERY `vJmp` (both conditional and unconditional), VMP 3.12 pushes all live
	// architectural registers onto the VSP stack (`[VSP .. InitSP-wsz]`), using a
	// per-branch-point slot permutation!
	BoundarySlotToReg map[uint64]uint8 // stack VA -> native GPR at current vJmp boundary
}

type handlerMemAccess struct {
	addr uint64
	sz   uint8
}

// BlockTrace is the complete result of tracing one basic block via ExecState.TraceBlock.
type BlockTrace struct {
	ExitKind      BlockExitKind
	StartKey      uint64 // VIP (for VM block) or native PC (for Mut/native block)
	EndPC         uint64
	Stmts         []IRStmt
	OutRegs       [16]ExprID // symbolic architectural regs relative to block-entry ERegIn
	Cond          ExprID     // non-zero => True branch
	TrueKey       uint64
	FalseKey      uint64
	TrueState     *ExecState
	FalseState    *ExecState
	CallInfo      CallSiteInfo
	StackPop      uint16
	HandlerCount  int
	LUTSynthCount int
	Steps         int
	Err           error
}

const (
	execStackBase64 = uint64(0x0000007000000000)
	execStackBase32 = uint64(0x00180000)
	execStackSize   = 0x40000 // 256 KiB flat stack (handles large MSVC __chkstk frames cleanly!)
	execArgBufOff   = 0x1000  // pointer-arg scratch buffer inside stack region (safe non-VSP low area)
	execArgBufLen   = 0x4000
	execInitSPOff   = 0x3E000 // room for stack args above InitSP (+0x2000) and large C++ + VM stack below (-0x39000)
	execRetSent64   = uint64(0x000000DEADBEEF00)
	execRetSent32   = uint64(0xDEADBEE0)
)

// NewFuncExecState constructs an initial dual-lane ExecState at cand.EntryRVA,
// seeding all architectural GPRs with deterministic non-degenerate concrete values
// and symbolic ERegIn(w, reg) nodes, and probing VM register roles for Virt/Ultra.
func NewFuncExecState(img *pe.Image, vmpInfo pe.VMPSectionInfo, cand CandidateFunc, arena *ExprArena, cache *LUTCache) (*ExecState, error) {
	if img == nil {
		return nil, fmt.Errorf("devirt: nil PE image")
	}
	if arena == nil {
		arena = NewExprArena()
	}
	if len(vmpInfo.VMPIndices) == 0 && len(vmpInfo.OrigIndices) == 0 {
		vmpInfo = img.ClassifyVMP()
	}
	vmpSet := make(map[int]bool, len(vmpInfo.VMPIndices))
	for _, idx := range vmpInfo.VMPIndices {
		vmpSet[idx] = true
	}

	s := &ExecState{
		Img:      img,
		VMPInfo:  vmpInfo,
		VMPSet:   vmpSet,
		Cand:     cand,
		Is64:     img.Is64,
		Arena:    arena,
		Cache:    cache,
		DecCache: cache.DecodeCacheFor(img),
		Flags:    0x202,
		StackMem: make([]byte, execStackSize),
		ExtraMem: make(map[uint64]byte, 64),
		SymMem:   make(map[uint64]symMemEntry, 256),
	}

	if img.Is64 {
		s.WordBits = 64
		s.WordSize = 8
		s.StackBase = execStackBase64
		s.Roles.RetSentinel = execRetSent64
	} else {
		s.WordBits = 32
		s.WordSize = 4
		s.StackBase = execStackBase32
		s.Roles.RetSentinel = execRetSent32
	}
	s.ArgBufBase = s.StackBase + execArgBufOff
	s.ArgBufSize = execArgBufLen
	s.Roles.StackBase = s.StackBase
	s.Roles.InitSP = s.StackBase + execInitSPOff
	s.Roles.VMStackLo = s.StackBase + execArgBufOff + execArgBufLen
	s.Roles.VMStackHi = s.Roles.InitSP
	s.Roles.HBaseReg = -1
	s.Roles.VIPReg = -1
	s.Roles.VSPReg = -1
	s.Roles.KeyReg = -1
	s.Roles.SlotToReg = make(map[int64]uint8, 16)

	// Populate deterministic non-zero contents in the pointer-arg scratch buffer so
	// memory-reading loops (e.g., func_hash_buf(ptr, len)) have clean concrete inputs.
	for i := uint64(0); i < 64; i++ {
		s.StackMem[execArgBufOff+i] = byte('A' + (i % 26))
	}

	// Deterministic, distinct, small-ish concrete register seeds (avoiding 0/1 collisions
	// and keeping loop counts tiny if a register is used as a loop bound!).
	seedRegs := [16]uint64{
		0x101, // RAX
		0x103, // RCX (often Win64 arg0 — overridden below if pointer-like probe needs it)
		0x004, // RDX (Win64 arg1 — small loop count 4!)
		0x107, // RBX
		s.Roles.InitSP,
		s.Roles.InitSP + 0x100, // RBP
		0x10B,                  // RSI
		0x10D,                  // RDI
		0x005,                  // R8
		0x006,                  // R9
		0x111,                  // R10
		0x113,                  // R11
		0x115,                  // R12
		0x117,                  // R13
		0x119,                  // R14
		0x11B,                  // R15
	}

	numRegs := 16
	if !s.Is64 {
		numRegs = 8
	}
	for r := 0; r < numRegs; r++ {
		c := seedRegs[r] & MaskFor(s.WordBits)
		// RSP starts concrete (InitSP) so VM stack-alignment checks like `cmp rsp, ...`
		// inside vm_entry evaluate as constants rather than fake user branches!
		// Non-RSP registers start symbolic ERegIn(WordBits, r).
		sym := arena.RegIn(s.WordBits, uint8(r))
		if r == x86.RSP {
			sym = arena.Const(s.WordBits, c)
		}
		s.Regs[r] = SymVal{
			Conc: c,
			Sym:  sym,
		}
	}
	// Write RetSentinel at [InitSP] and seed caller stack arguments on x86 (and shadow space on x64).
	s.writeConcMem(s.Roles.InitSP, s.WordSize, s.Roles.RetSentinel)
	for i := int64(1); i <= 8; i++ {
		off := i * int64(s.WordSize)
		addr := uint64(int64(s.Roles.InitSP) + off)
		val := uint64(0x10 + i*3)
		if i == 1 {
			val = 0x13
		} else if i == 2 {
			val = 0x04
		}
		s.writeConcMem(addr, s.WordSize, val)
		// Note: we do NOT pre-populate SymMem for caller stack slots; readMem lazily
		// synthesizes EStackIn(bits, addr - InitSP) whenever an unwritten caller stack
		// address >= InitSP is read!
	}

	s.PC = img.ImageBase + uint64(cand.EntryRVA)

	// For Virt / Ultra functions, run a fast concrete pre-probe to infer VM architectural
	// registers (HBaseReg, VSPReg, VIPReg, KeyReg, Backward) and detect whether an argument
	// register is dereferenced as a pointer (in which case we point it at ArgBufBase so the
	// concrete lane never faults during dual-lane tracing).
	if cand.Kind == KindVirt || cand.Kind == KindUltra {
		roles, ptrRegs := s.probeVMRoles()
		if ptrRegs != 0 {
			for r := 0; r < numRegs; r++ {
				if (ptrRegs & (1 << r)) != 0 {
					s.Regs[r].Conc = s.ArgBufBase
				}
			}
			// Also check x86 stack arg1 if bit 16 set.
			if (ptrRegs & (1 << 16)) != 0 {
				s.writeConcMem(s.Roles.InitSP+uint64(s.WordSize), s.WordSize, s.ArgBufBase)
			}
			roles, _ = s.probeVMRoles()
		}
		if roles.Valid {
			s.Roles = roles
		}
	}

	return s, nil
}

// Snapshot deep-copies the execution state so CFG exploration can branch cleanly
// along both True and False paths without sharing mutable stack/overlay slices.
func (s *ExecState) Snapshot() *ExecState {
	cp := *s
	cp.StackMem = make([]byte, len(s.StackMem))
	copy(cp.StackMem, s.StackMem)
	cp.ExtraMem = make(map[uint64]byte, len(s.ExtraMem))
	for k, v := range s.ExtraMem {
		cp.ExtraMem[k] = v
	}
	cp.SymMem = make(map[uint64]symMemEntry, len(s.SymMem))
	for k, v := range s.SymMem {
		cp.SymMem[k] = v
	}
	if s.Roles.SlotToReg != nil {
		cp.Roles.SlotToReg = make(map[int64]uint8, len(s.Roles.SlotToReg))
		for k, v := range s.Roles.SlotToReg {
			cp.Roles.SlotToReg[k] = v
		}
	}
	if s.BoundarySlotToReg != nil {
		cp.BoundarySlotToReg = make(map[uint64]uint8, len(s.BoundarySlotToReg))
		for k, v := range s.BoundarySlotToReg {
			cp.BoundarySlotToReg[k] = v
		}
	}
	cp.Stmts = nil
	cp.HandlerCount = 0
	cp.LUTSynthCount = 0
	cp.handlerActive = false
	cp.handlerSnapStack = nil
	cp.handlerSnapExtra = nil
	cp.handlerSnapSym = nil
	cp.handlerReads = nil
	cp.handlerWrites = nil
	cp.handlerReadSeen = nil
	cp.handlerWriteSeen = nil
	return &cp
}

// CurrentKey returns the CFG block key for the current execution point:
// VIP when executing inside a VM bytecode stream, otherwise native PC.
func (s *ExecState) CurrentKey() uint64 {
	if s.InVM && s.Roles.Valid && s.Roles.VIPReg >= 0 {
		return s.Regs[s.Roles.VIPReg].Conc
	}
	return s.PC
}

// inferVSPBoundarySlots analyzes the live VSP stack frame `[VSP .. InitSP-wsz]` at a
// VMP 3.12 `vJmp` basic-block boundary and infers an exact `stackVA -> architectural GPR`
// mapping!
//
// In VMP 3.12, every `vJmp` basic block entry expects a full saved architectural register
// frame pushed onto the VSP stack (17 qwords on x64 = 15 GPRs + RFLAGS + image-delta;
// 9 dwords on x86 = 7 GPRs + EFLAGS + image-delta). Unchanged registers still carry
// pure `ERegIn(WordBits, r)` in `SymMem[addr]`. The 1-3 modified live registers sit in
// the remaining non-flag, non-image-delta slots and are mapped deterministically to the
// unassigned architectural GPRs (preferring matching `ERegIn` or `vExit` probe when available!).
func (s *ExecState) inferVSPBoundarySlots() map[uint64]uint8 {
	if !s.InVM || !s.Roles.Valid || s.Roles.VSPReg < 0 {
		return nil
	}
	vsp := s.Regs[s.Roles.VSPReg].Conc
	wsz := uint64(s.WordSize)
	if vsp >= s.Roles.InitSP || s.Roles.InitSP-vsp > wsz*24 {
		return nil
	}
	numSlots := (s.Roles.InitSP - vsp) / wsz
	expectedRegs := uint64(15) // x64: all 16 GPRs except RSP
	if !s.Is64 {
		expectedRegs = 7 // x86: all 8 GPRs except ESP
	}
	// A full vJmp boundary frame has expectedRegs + 2 slots (GPRs + flags + image-delta),
	// or expectedRegs + 1 slots (if no image-delta).
	if numSlots < expectedRegs || numSlots > expectedRegs+4 {
		return nil
	}

	numRegs := 16
	if !s.Is64 {
		numRegs = 8
	}

	mapping := make(map[uint64]uint8, numRegs)
	usedReg := make([]bool, numRegs)
	usedReg[x86.RSP] = true // RSP is never pushed in the VSP reg frame

	var unmatchedSlots []uint64
	for i := uint64(0); i < numSlots; i++ {
		addr := vsp + i*wsz
		ent, hasSym := s.SymMem[addr]
		if hasSym && ent.sz == s.WordSize {
			e := s.Arena.Get(ent.sym)
			if e.Op == ERegIn && e.Width == s.WordBits && int(e.Aux) < numRegs && !usedReg[e.Aux] {
				mapping[addr] = e.Aux
				usedReg[e.Aux] = true
				continue
			}
		}
		unmatchedSlots = append(unmatchedSlots, addr)
	}

	// Count how many GPRs remain unassigned.
	var freeRegs []uint8
	for r := 0; r < numRegs; r++ {
		if !usedReg[r] {
			freeRegs = append(freeRegs, uint8(r))
		}
	}

	// If we didn't match at least half the GPRs directly via ERegIn, this VSP frame might
	// not be a full context-push boundary (e.g. mid-expression stack).
	if len(mapping) < int(expectedRegs)/2 {
		return nil
	}

	// Filter out the synthetic RFLAGS slot and image-delta (0) slot from unmatchedSlots!
	// - RFLAGS slot: concrete value looks like x86 flags (bit 1 = 0x2, IF = 0x200 => `(conc & 0xFFFFF000) == 0 && (conc & 0x202) == 0x202`)
	//   OR its symbolic expression is a flag-mask formula (contains `+ 0x202`).
	// - Image-delta slot: ALWAYS `0` (concrete 0 AND `EConst(0)` in SymMem, not overwritten with a user reg!) —
	//   actually if there are `len(unmatchedSlots) > len(freeRegs)`, we know exactly how many
	//   non-GPR metadata slots exist (`extra = len(unmatchedSlots) - len(freeRegs)`), typically 2 (flags + image-delta)!
	extra := len(unmatchedSlots) - len(freeRegs)
	var regSlots []uint64
	skippedFlags := false
	skippedDelta := false
	for _, addr := range unmatchedSlots {
		conc := s.readConcMem(addr, s.WordSize)
		isConstZero := false
		if ent, ok := s.SymMem[addr]; ok {
			if cv, isC := s.Arena.IsConst(ent.sym); isC && cv == 0 {
				isConstZero = true
			}
		} else if conc == 0 {
			isConstZero = true
		}

		// Skip RFLAGS slot first (one slot with `(conc & 0xFFFFF202) == 0x202` and `< 0x1000`).
		if extra > 0 && !skippedFlags && conc < 0x2000 && (conc&0x202) == 0x202 {
			skippedFlags = true
			extra--
			continue
		}
		// Skip image-delta slot (concrete 0 with no symbolic formula, or EConst(0) when extra > 0).
		// Note: if two slots are 0 (e.g. `xor r8, r8` + image-delta=0), VMP places the image-delta
		// slot untouched since vm_entry (where it was pushed as `0` by `push 0`!). Check whether
		// `addr` was NOT overwritten with a non-const expression.
		if extra > 0 && !skippedDelta && isConstZero {
			skippedDelta = true
			extra--
			continue
		}
		regSlots = append(regSlots, addr)
	}
	// If still more slots than freeRegs, drop any remaining concrete-zero or small-const slots.
	for len(regSlots) > len(freeRegs) {
		dropped := false
		for i := len(regSlots) - 1; i >= 0; i-- {
			conc := s.readConcMem(regSlots[i], s.WordSize)
			if conc == 0 {
				regSlots = append(regSlots[:i], regSlots[i+1:]...)
				dropped = true
				break
			}
		}
		if !dropped {
			regSlots = regSlots[:len(freeRegs)]
		}
	}

	// Assign remaining freeRegs to remaining regSlots deterministically!
	// Even better: if we can probe which GPR each slot maps to via `vExit` (on a short concrete
	// run if FalseState exits directly), we'd get 100% exact native register identity; otherwise,
	// since ALL blocks entering this `keyVIP` share the EXACT same slot layout (and `OutRegs`
	// writes to `mapping[addr]` while `ResetBlockSymbols` reads `ERegIn(mapping[addr])` from `addr`),
	// ANY bijection between `regSlots` and `freeRegs` is 100% internally consistent across every
	// loop back-edge and join point — EXCEPT for `vExit` (which maps the final slots to real
	// architectural regs like RAX/EAX)!
	// Checking whether `freeRegs` contains `RAX` (0) and `regSlots` contains the FNV/return slot
	// isn't even needed if the exit block executes `vExit` to native regs: in the exit block,
	// `vExit` pops `mapping[addr]` straight into native `RAX`, so `BB_exit.OutRegs[RAX] = ERegIn(mapping[addr])`!
	// Wait: that means ANY consistent bijection at a given `keyVIP` is 100% EXACT end-to-end!!
	for i := 0; i < len(regSlots) && i < len(freeRegs); i++ {
		mapping[regSlots[i]] = freeRegs[i]
	}

	return mapping
}

// ResetBlockSymbols resets the symbolic state at a new CFG basic-block boundary so
// all expressions produced inside this block are expressed cleanly in terms of
// block-entry ERegIn(w, reg) (and caller EStackIn(w, off)), while preserving all
// concrete register/memory/VM values.
func (s *ExecState) ResetBlockSymbols(arena *ExprArena) {
	if arena != nil {
		s.Arena = arena
	}
	s.Stmts = nil
	s.HandlerCount = 0
	s.LUTSynthCount = 0
	s.SymF = symFlagState{}

	numRegs := 16
	if !s.Is64 {
		numRegs = 8
	}

	if !s.InVM {
		// Native / Mutation block: every architectural register except RSP starts as ERegIn(w, r).
		for r := 0; r < numRegs; r++ {
			if r == x86.RSP {
				s.Regs[r].Sym = s.Arena.Const(s.WordBits, s.Regs[r].Conc)
			} else {
				s.Regs[r].Sym = s.Arena.RegIn(s.WordBits, uint8(r))
			}
		}
		clear(s.SymMem)
		return
	}

	// Inside VM basic block (after a conditional or unconditional `vJmp` split):
	// Preserve VM infrastructure registers (HBASE, VIP, VSP, RSP, Key) as concrete constants
	// so dispatcher arithmetic stays concrete.
	for r := 0; r < numRegs; r++ {
		s.Regs[r].Sym = s.Arena.Const(s.WordBits, s.Regs[r].Conc)
	}
	clear(s.SymMem)

	// Prefer the exact VSP boundary frame mapping (`BoundarySlotToReg`) captured at `vJmp`!
	// In VMP 3.12, at every `vJmp` boundary, ALL live architectural registers sit on the VSP
	// stack `[VSP .. InitSP-wsz]`, while flags & image-delta remain concrete constants so the
	// target block's `vPopReg` prologue loads every architectural register cleanly without
	// corrupting the image-delta slot!
	if len(s.BoundarySlotToReg) > 0 {
		for addr, reg := range s.BoundarySlotToReg {
			if int(reg) >= numRegs {
				continue
			}
			s.SymMem[addr] = symMemEntry{
				sz:  s.WordSize,
				sym: s.Arena.RegIn(s.WordBits, reg),
			}
		}
		return
	}

	// Fallback: VMContext slots recorded during vm_entry.
	if s.Roles.Valid && s.Roles.CtxBase != 0 && len(s.Roles.SlotToReg) > 0 {
		for off, reg := range s.Roles.SlotToReg {
			if int(reg) >= numRegs {
				continue
			}
			addr := uint64(int64(s.Roles.CtxBase) + off)
			s.SymMem[addr] = symMemEntry{
				sz:  s.WordSize,
				sym: s.Arena.RegIn(s.WordBits, reg),
			}
		}
	}
}

// ExtractVMOutRegs reads the current symbolic values of all architectural GPRs:
// outside the VM this is simply s.Regs[r].Sym; inside the VM it reads the live
// VSP boundary frame (`BoundarySlotToReg`) or `VMContext` slots (`SlotToReg`),
// returning ExprInvalid for unchanged registers.
func (s *ExecState) ExtractVMOutRegs() [16]ExprID {
	var out [16]ExprID
	numRegs := 16
	if !s.Is64 {
		numRegs = 8
	}
	if !s.InVM {
		for r := 0; r < numRegs; r++ {
			sym := s.Regs[r].Sym
			if sym == ExprInvalid || sym == s.Arena.RegIn(s.WordBits, uint8(r)) {
				continue
			}
			out[r] = sym
		}
		return out
	}
	if len(s.BoundarySlotToReg) > 0 {
		for addr, reg := range s.BoundarySlotToReg {
			if int(reg) >= numRegs {
				continue
			}
			val := s.readMemRaw(addr, s.WordSize, x86.SegNone, false)
			if val.Sym == ExprInvalid || val.Sym == s.Arena.RegIn(s.WordBits, reg) {
				continue
			}
			out[reg] = val.Sym
		}
		return out
	}
	if s.Roles.Valid && s.Roles.CtxBase != 0 && len(s.Roles.SlotToReg) > 0 {
		for off, reg := range s.Roles.SlotToReg {
			if int(reg) >= numRegs {
				continue
			}
			addr := uint64(int64(s.Roles.CtxBase) + off)
			val := s.readMemRaw(addr, s.WordSize, x86.SegNone, false)
			if val.Sym == ExprInvalid || val.Sym == s.Arena.RegIn(s.WordBits, reg) {
				continue
			}
			out[reg] = val.Sym
		}
	}
	return out
}

// isVMPVA returns true if va lies in one of the PE image's VMP sections.
func (s *ExecState) isVMPVA(va uint64) bool {
	idx := s.Img.SectionOfVA(va)
	return idx >= 0 && s.VMPSet[idx]
}

// isChkstkHelper detects MSVC x64/x86 `__chkstk` stack-probe helpers (`sub rsp, 0x10; mov [rsp], r10; ... gs:[0x10]`)
// which preserve all registers (especially RAX holding frame size for `sub rsp, rax` right after the call).
func (s *ExecState) isChkstkHelper(va uint64) bool {
	if s.Img == nil || !s.Is64 || !s.Img.InImage(va) {
		return false
	}
	rva := uint32(va - s.Img.ImageBase)
	b, ok := s.Img.ReadBytesRVA(rva, 32)
	if !ok || len(b) < 28 {
		return false
	}
	// Classic MSVC x64 __chkstk signature:
	//   48 83 EC 10          sub rsp, 0x10
	//   4C 89 14 24          mov [rsp], r10
	//   4C 89 5C 24 08       mov [rsp+8], r11
	return b[0] == 0x48 && b[1] == 0x83 && b[2] == 0xEC && b[3] == 0x10 &&
		b[4] == 0x4C && b[5] == 0x89 && b[6] == 0x14 && b[7] == 0x24 &&
		b[8] == 0x4C && b[9] == 0x89 && b[10] == 0x5C && b[11] == 0x24 && b[12] == 0x08
}

// isIATSlotVA returns true if va addresses a PE Import Address Table slot (e.g. inside .vmpiat/.idata).
func (s *ExecState) isIATSlotVA(va uint64) bool {
	if s.Img == nil || !s.Img.InImage(va) {
		return false
	}
	rva := uint32(va - s.Img.ImageBase)
	iatDir := s.Img.DataDirs[pe.DirIAT]
	if iatDir.RVA != 0 && iatDir.Size > 0 && rva >= iatDir.RVA && rva < iatDir.RVA+iatDir.Size {
		return true
	}
	for _, imp := range s.Img.Imports {
		if imp.IATRVA == rva {
			return true
		}
	}
	return false
}

// isInternalVMStack returns true if addr is inside the VM's private stack/context frame
// (below function-entry RSP/ESP and above the pointer-arg scratch region).
func (s *ExecState) isInternalVMStack(addr uint64) bool {
	return addr >= s.Roles.VMStackLo && addr < s.Roles.InitSP
}

// isCallerStack returns true if addr lies at or above function-entry RSP/ESP inside the stack slice.
func (s *ExecState) isCallerStack(addr uint64) bool {
	return addr >= s.Roles.InitSP && addr < s.StackBase+uint64(len(s.StackMem))
}

// isStackAddr returns true if addr falls anywhere inside the allocated flat stack slice.
func (s *ExecState) isStackAddr(addr uint64) bool {
	return addr >= s.StackBase && addr < s.StackBase+uint64(len(s.StackMem))
}

// maskAddr truncates virtual addresses to 32-bit in PE32 mode.
func (s *ExecState) maskAddr(addr uint64) uint64 {
	if !s.Is64 {
		return addr & 0xFFFFFFFF
	}
	return addr
}

func (s *ExecState) readConcByte(addr uint64) byte {
	addr = s.maskAddr(addr)
	if addr >= s.StackBase && addr < s.StackBase+uint64(len(s.StackMem)) {
		return s.StackMem[addr-s.StackBase]
	}
	if b, ok := s.ExtraMem[addr]; ok {
		return b
	}
	if b, ok := s.Img.ReadU8(addr); ok {
		return b
	}
	return 0
}

func (s *ExecState) writeConcByte(addr uint64, b byte) {
	addr = s.maskAddr(addr)
	if addr >= s.StackBase && addr < s.StackBase+uint64(len(s.StackMem)) {
		s.StackMem[addr-s.StackBase] = b
		return
	}
	s.ExtraMem[addr] = b
}

func (s *ExecState) readConcMem(addr uint64, sz uint8) uint64 {
	addr = s.maskAddr(addr)
	if addr >= s.StackBase && addr-s.StackBase <= uint64(len(s.StackMem)) && uint64(sz) <= uint64(len(s.StackMem))-(addr-s.StackBase) {
		off := addr - s.StackBase
		switch sz {
		case 1:
			return uint64(s.StackMem[off])
		case 2:
			return uint64(binary.LittleEndian.Uint16(s.StackMem[off:]))
		case 4:
			return uint64(binary.LittleEndian.Uint32(s.StackMem[off:]))
		case 8:
			return binary.LittleEndian.Uint64(s.StackMem[off:])
		}
	}
	var v uint64
	for i := uint8(0); i < sz; i++ {
		v |= uint64(s.readConcByte(addr+uint64(i))) << (8 * i)
	}
	return v
}

func (s *ExecState) writeConcMem(addr uint64, sz uint8, val uint64) {
	addr = s.maskAddr(addr)
	if addr >= s.StackBase && addr-s.StackBase <= uint64(len(s.StackMem)) && uint64(sz) <= uint64(len(s.StackMem))-(addr-s.StackBase) {
		off := addr - s.StackBase
		switch sz {
		case 1:
			s.StackMem[off] = byte(val)
			return
		case 2:
			binary.LittleEndian.PutUint16(s.StackMem[off:], uint16(val))
			return
		case 4:
			binary.LittleEndian.PutUint32(s.StackMem[off:], uint32(val))
			return
		case 8:
			binary.LittleEndian.PutUint64(s.StackMem[off:], val)
			return
		}
	}
	for i := uint8(0); i < sz; i++ {
		s.writeConcByte(addr+uint64(i), byte(val>>(8*i)))
	}
}

// tryResolveBranchlessStackLoad resolves VMP 3.12's branchless conditional vJmp pattern:
// `[VSP + offset(flags)]`, where offset(flags) evaluates to two concrete VM stack addresses
// (one when condition==1 and one when condition==0). Returns `ESelect(cond, slot1, slot0)`.
func (s *ExecState) tryResolveBranchlessStackLoad(addrSym ExprID, sz uint8) ExprID {
	cmpID := s.findFirstCmp(addrSym, 0)
	if cmpID == ExprInvalid {
		return ExprInvalid
	}
	a1, ok1 := s.Arena.EvalWith(addrSym, func(id ExprID, _ Expr) (uint64, bool) {
		if id == cmpID {
			return 1, true
		}
		return 0, false
	})
	a0, ok0 := s.Arena.EvalWith(addrSym, func(id ExprID, _ Expr) (uint64, bool) {
		if id == cmpID {
			return 0, true
		}
		return 0, false
	})
	if !ok1 || !ok0 || a1 == a0 {
		return ExprInvalid
	}
	a1 = s.maskAddr(a1)
	a0 = s.maskAddr(a0)
	if !s.isStackAddr(a1) || !s.isStackAddr(a0) {
		return ExprInvalid
	}
	v1 := s.readMemRaw(a1, sz, x86.SegSS, false)
	v0 := s.readMemRaw(a0, sz, x86.SegSS, false)
	return s.Arena.Select(sz*8, cmpID, v1.Sym, v0.Sym)
}

// buildSymFlags constructs a symbolic RFLAGS bitmask encoding CF(0), ZF(6), SF(7), OF(11)
// when SymF carries a non-constant comparison/arithmetic result; otherwise returns EConst.
func (s *ExecState) buildSymFlags(wb uint8, flConc uint64) ExprID {
	if !s.SymF.valid {
		return s.Arena.Const(wb, flConc)
	}
	// Check if SymF depends on any non-constant expression at all.
	hasSym := false
	if s.SymF.lhs != ExprInvalid {
		if _, c := s.Arena.IsConst(s.SymF.lhs); !c {
			hasSym = true
		}
	}
	if !hasSym && s.SymF.rhs != ExprInvalid {
		if _, c := s.Arena.IsConst(s.SymF.rhs); !c {
			hasSym = true
		}
	}
	if !hasSym && s.SymF.res != ExprInvalid {
		if _, c := s.Arena.IsConst(s.SymF.res); !c {
			hasSym = true
		}
	}
	if !hasSym {
		return s.Arena.Const(wb, flConc)
	}

	// Base constant flags (preserve fixed bit 1 = 0x2, IF = 0x200, DF, PF/AF concrete).
	base := flConc &^ (x86.FlagCF | x86.FlagZF | x86.FlagSF | x86.FlagOF)
	acc := s.Arena.Const(wb, base)

	addFlagBit := func(cc uint8, bitPos uint64) {
		c := s.evalCCSym(cc)
		term := s.Arena.Un(EZExt, wb, c)
		if bitPos > 0 {
			term = s.Arena.Bin(EShl, wb, term, s.Arena.Const(wb, bitPos))
		}
		acc = s.Arena.Bin(EOr, wb, acc, term)
	}
	addFlagBit(x86.CC_B, 0)  // CF (bit 0)
	addFlagBit(x86.CC_E, 6)  // ZF (bit 6)
	addFlagBit(x86.CC_S, 7)  // SF (bit 7)
	addFlagBit(x86.CC_O, 11) // OF (bit 11)
	return acc
}

// isConcreteAddr returns true if addrSym is a constant (no input dependence).
func (s *ExecState) isConcreteAddr(addrSym ExprID) bool {
	if addrSym == ExprInvalid {
		return true
	}
	_, ok := s.Arena.IsConst(addrSym)
	return ok
}

// readMem reads sz bytes from (addrConc, addrSym) with segment override seg.
// - Internal stack/VMContext/VSP reads resolve through SymMem (exact or sub-slice)
// - Caller stack reads (>= InitSP) lazily produce EStackIn(bits, addr - InitSP)
// - Symbolic pointer dereferences (e.g. [rcx + i] in func_hash_buf) emit ELoad(bits, addrSym, seg)
// - Constant image reads (bytecode, LUT tables, rodata) return EConst(bits, conc)
const (
	maxHandlerReads  = 512
	maxHandlerWrites = 512
)

func (s *ExecState) readMem(addrConc uint64, addrSym ExprID, sz uint8, seg uint8) SymVal {
	symPtr := !s.isConcreteAddr(addrSym)
	if s.handlerActive && !s.inLUTSynthesis {
		// Record unique stack-frame reads (deduplicated by addr so loop spills never crowd out
		// the real VSP/VMContext operand reads!).
		if s.isStackAddr(addrConc) {
			if s.handlerReadSeen == nil {
				s.handlerReadSeen = make(map[uint64]uint8, 32)
			}
			if prevSz, seen := s.handlerReadSeen[addrConc]; !seen || sz > prevSz {
				if len(s.handlerReadSeen) < maxHandlerReads {
					s.handlerReadSeen[addrConc] = sz
					s.handlerReads = append(s.handlerReads, handlerMemAccess{addr: addrConc, sz: sz})
				}
			}
		}
		// Detect LUT table reads inside VMP sections: 16-bit table entry indexed by a symbolic nibble!
		if symPtr && s.isVMPVA(addrConc) {
			s.handlerSymTableHit = true
			if s.handlerTableVA == 0 {
				s.handlerTableVA = addrConc
			}
		} else if sz == 2 && s.handlerTableVA == 0 && s.isVMPVA(addrConc) {
			s.handlerTableVA = addrConc
		}
	}
	return s.readMemRaw(addrConc, sz, seg, symPtr, addrSym)
}

func (s *ExecState) readMemRaw(addrConc uint64, sz uint8, seg uint8, symPtr bool, addrSymOpt ...ExprID) SymVal {
	addrConc = s.maskAddr(addrConc)
	bitsW := sz * 8
	conc := s.readConcMem(addrConc, sz)

	var addrSym ExprID
	if len(addrSymOpt) > 0 {
		addrSym = addrSymOpt[0]
	}

	// Segment-prefixed reads (e.g., fs:[0x30], gs:[0x60]) are always explicit ELoad,
	// with plausible synthetic concrete TEB/PEB pointers so PEB/TLS reads in VMP code don't null-deref!
	if seg == x86.SegFS || seg == x86.SegGS {
		if addrSym == ExprInvalid {
			addrSym = s.Arena.Const(s.WordBits, addrConc)
		}
		segConc := conc
		if s.Is64 && seg == x86.SegGS {
			switch addrConc {
			case 0x30: // TEB.Self
				segConc = 0x60000000
			case 0x58: // TEB.ThreadLocalStoragePointer
				segConc = 0x60004000
			case 0x60: // TEB.ProcessEnvironmentBlock (PEB)
				segConc = 0x60002000
			}
		} else if !s.Is64 && seg == x86.SegFS {
			switch addrConc {
			case 0x18: // TEB.Self
				segConc = 0x60000000
			case 0x2C: // TEB.ThreadLocalStoragePointer
				segConc = 0x60004000
			case 0x30: // TEB.ProcessEnvironmentBlock (PEB)
				segConc = 0x60002000
			}
		}
		return SymVal{Conc: segConc, Sym: s.Arena.Load(bitsW, addrSym, seg)}
	}

	// 1. Exact or sub-slice symbolic match in SymMem (covers VMContext, VSP, and local stack spills).
	if ent, ok := s.SymMem[addrConc]; ok && ent.sz == sz {
		return SymVal{Conc: conc, Sym: ent.sym}
	}
	for off := uint64(0); off < 8; off++ {
		if addrConc < off {
			break
		}
		base := addrConc - off
		if ent, ok := s.SymMem[base]; ok && off+uint64(sz) <= uint64(ent.sz) {
			var e ExprID
			if off == 0 {
				e = s.Arena.Un(ETrunc, bitsW, ent.sym)
			} else {
				srcW := s.Arena.Get(ent.sym).Width
				shifted := s.Arena.Bin(EShr, srcW, ent.sym, s.Arena.Const(srcW, off*8))
				e = s.Arena.Un(ETrunc, bitsW, shifted)
			}
			return SymVal{Conc: conc, Sym: e}
		}
	}
	// Reassemble wider read from contiguous smaller writes (e.g. 2x32-bit writes -> 64-bit read).
	if sz > 1 {
		if reassembled := s.tryReassembleSymMem(addrConc, sz); reassembled != ExprInvalid {
			return SymVal{Conc: conc, Sym: reassembled}
		}
	}

	// 2. Unwritten caller stack slot ([InitSP + off]) -> EStackIn(bitsW, off)!
	if s.isCallerStack(addrConc) && !symPtr {
		off := int64(addrConc) - int64(s.Roles.InitSP)
		return SymVal{Conc: conc, Sym: s.Arena.StackIn(bitsW, off)}
	}

	// 3. Symbolic pointer load:
	//    - If reading inside the internal VM stack (`isInternalVMStack(addrConc)`) with a symbolic
	//      address (e.g. VMP 3.12's branchless conditional `vJmp`: `[VSP + (flag_bit * W)]`!),
	//      check if the address depends on a symbolic flag/comparison selecting between two adjacent
	//      stack slots and synthesize `ESelect(cond, slot1, slot0)` directly!
	//    - Otherwise (caller pointer buffer like `func_hash_buf(ptr, len)`), emit `ELoad`!
	if symPtr {
		if s.isInternalVMStack(addrConc) {
			if sel := s.tryResolveBranchlessStackLoad(addrSym, sz); sel != ExprInvalid {
				return SymVal{Conc: conc, Sym: sel}
			}
			return SymVal{Conc: conc, Sym: s.Arena.Load(bitsW, addrSym, seg)}
		}
		if !s.isVMPVA(addrConc) {
			return SymVal{Conc: conc, Sym: s.Arena.Load(bitsW, addrSym, seg)}
		}
	}

	// 4. Writable global memory read (e.g. .data / .bss) inside image, non-VMP:
	// if read from non-VMP writable data section at a constant address, preserve as ELoad
	// unless it is read-only (.rdata/.text/.vmp).
	if !s.isStackAddr(addrConc) && !s.isVMPVA(addrConc) {
		secIdx := s.Img.SectionOfVA(addrConc)
		if secIdx >= 0 && (s.Img.Sections[secIdx].Characteristics&pe.SCN_MEM_WRITE) != 0 {
			if addrSym == ExprInvalid {
				addrSym = s.Arena.Const(s.WordBits, addrConc)
			}
			return SymVal{Conc: conc, Sym: s.Arena.Load(bitsW, addrSym, seg)}
		}
	}

	return SymVal{Conc: conc, Sym: s.Arena.Const(bitsW, conc)}
}

func (s *ExecState) tryReassembleSymMem(addr uint64, sz uint8) ExprID {
	bitsW := sz * 8
	// Common case: two half-sized symbolic writes (e.g. 4+4 for 8, 2+2 for 4, 1+1 for 2).
	half := sz / 2
	lo, okLo := s.SymMem[addr]
	hi, okHi := s.SymMem[addr+uint64(half)]
	if okLo && okHi && lo.sz == half && hi.sz == half {
		loZ := s.Arena.Un(EZExt, bitsW, lo.sym)
		hiZ := s.Arena.Bin(EShl, bitsW, s.Arena.Un(EZExt, bitsW, hi.sym), s.Arena.Const(bitsW, uint64(half)*8))
		return s.Arena.Bin(EOr, bitsW, loZ, hiZ)
	}
	// Byte-by-byte reassembly if at least one byte is symbolic.
	anySym := false
	for i := uint64(0); i < uint64(sz); i++ {
		if ent, ok := s.SymMem[addr+i]; ok && ent.sz == 1 {
			anySym = true
		}
	}
	if !anySym {
		return ExprInvalid
	}
	acc := s.Arena.Const(bitsW, 0)
	for i := uint64(0); i < uint64(sz); i++ {
		var bSym ExprID
		if ent, ok := s.SymMem[addr+i]; ok && ent.sz == 1 {
			bSym = ent.sym
		} else {
			bSym = s.Arena.Const(8, uint64(s.readConcByte(addr+i)))
		}
		part := s.Arena.Un(EZExt, bitsW, bSym)
		if i > 0 {
			part = s.Arena.Bin(EShl, bitsW, part, s.Arena.Const(bitsW, i*8))
		}
		acc = s.Arena.Bin(EOr, bitsW, acc, part)
	}
	return acc
}

// writeMem writes val to (addrConc, addrSym) with segment override seg, updating
// concrete memory, SymMem shadow, and emitting a StmtStore whenever the write targets
// observable non-VM memory (caller pointer buffer, globals, or segment memory).
func (s *ExecState) writeMem(addrConc uint64, addrSym ExprID, sz uint8, seg uint8, val SymVal) {
	addrConc = s.maskAddr(addrConc)
	bitsW := sz * 8
	if s.handlerActive && !s.inLUTSynthesis && s.isStackAddr(addrConc) {
		if s.handlerWriteSeen == nil {
			s.handlerWriteSeen = make(map[uint64]uint8, 32)
		}
		if prevSz, seen := s.handlerWriteSeen[addrConc]; !seen || sz > prevSz {
			if len(s.handlerWriteSeen) < maxHandlerWrites {
				s.handlerWriteSeen[addrConc] = sz
				s.handlerWrites = append(s.handlerWrites, handlerMemAccess{addr: addrConc, sz: sz})
			}
		}
	}

	s.writeConcMem(addrConc, sz, val.Conc)

	// Invalidate any overlapping symbolic entries before installing the new write.
	for off := int64(-7); off < int64(sz); off++ {
		if off < 0 && addrConc < uint64(-off) {
			continue
		}
		a := uint64(int64(addrConc) + off)
		if ent, ok := s.SymMem[a]; ok {
			if a+uint64(ent.sz) > addrConc && a < addrConc+uint64(sz) {
				delete(s.SymMem, a)
			}
		}
	}

	sym := val.Sym
	if sym == ExprInvalid {
		sym = s.Arena.Const(bitsW, val.Conc)
	} else if s.Arena.Get(sym).Width != bitsW {
		sym = s.Arena.Un(ETrunc, bitsW, sym)
	}
	s.SymMem[addrConc] = symMemEntry{sz: sz, sym: sym}

	// Record architectural VMContext slot mapping during vm_entry:
	// When a pure ERegIn(WordBits, r) is pushed onto the stack below InitSP before VM starts
	// (or during the entry prologue), remember its address so once CtxBase stabilizes we know
	// slotOffset -> nativeReg!
	// (Handled explicitly in recordVMContextSlots after vm_entry completes.)

	// Emit IR StmtStore for observable writes outside the internal VM/local stack!
	if !s.isInternalVMStack(addrConc) && !s.isVMPVA(addrConc) {
		isSymPtr := !s.isConcreteAddr(addrSym)
		isSegWrite := seg == x86.SegFS || seg == x86.SegGS
		isGlobalWrite := !s.isStackAddr(addrConc)
		if isSymPtr || isSegWrite || isGlobalWrite {
			if addrSym == ExprInvalid {
				addrSym = s.Arena.Const(s.WordBits, addrConc)
			}
			s.Stmts = append(s.Stmts, IRStmt{
				Kind:  StmtStore,
				Addr:  addrSym,
				Val:   sym,
				Width: bitsW,
				Seg:   seg,
			})
		}
	}
}

// readReg reads a register (including AH..BH high bytes and sub-widths 1/2/4/8).
func (s *ExecState) readReg(reg uint8, sz uint8) SymVal {
	bitsW := sz * 8
	if reg >= x86.AH && reg <= x86.BH {
		idx := reg - x86.AH
		full := s.Regs[idx]
		c := (full.Conc >> 8) & 0xFF
		shifted := s.Arena.Bin(EShr, s.WordBits, full.Sym, s.Arena.Const(s.WordBits, 8))
		return SymVal{Conc: c, Sym: s.Arena.Un(ETrunc, 8, shifted)}
	}
	idx := reg & 15
	full := s.Regs[idx]
	m := MaskFor(bitsW)
	c := full.Conc & m
	if bitsW >= s.WordBits {
		return SymVal{Conc: c, Sym: full.Sym}
	}
	return SymVal{Conc: c, Sym: s.Arena.Un(ETrunc, bitsW, full.Sym)}
}

// writeReg writes a register obeying x86/x64 width semantics:
// - 64-bit write (or 32-bit in 32-bit mode): replaces full register
// - 32-bit write in x64 mode: zero-extends to 64 bits
// - 8-bit/16-bit write or AH..BH: preserves unaffected upper/lower bits
func (s *ExecState) writeReg(reg uint8, sz uint8, val SymVal) {
	bitsW := sz * 8
	m := MaskFor(bitsW)
	c := val.Conc & m
	sym := val.Sym
	if sym == ExprInvalid {
		sym = s.Arena.Const(bitsW, c)
	} else if s.Arena.Get(sym).Width != bitsW {
		if s.Arena.Get(sym).Width > bitsW {
			sym = s.Arena.Un(ETrunc, bitsW, sym)
		} else {
			sym = s.Arena.Un(EZExt, bitsW, sym)
		}
	}

	if reg >= x86.AH && reg <= x86.BH {
		idx := reg - x86.AH
		full := s.Regs[idx]
		nc := (full.Conc &^ 0xFF00) | (c << 8)
		cleared := s.Arena.Bin(EAnd, s.WordBits, full.Sym, s.Arena.Const(s.WordBits, ^uint64(0xFF00)))
		ins := s.Arena.Bin(EShl, s.WordBits, s.Arena.Un(EZExt, s.WordBits, sym), s.Arena.Const(s.WordBits, 8))
		s.Regs[idx] = SymVal{Conc: nc, Sym: s.Arena.Bin(EOr, s.WordBits, cleared, ins)}
		return
	}

	idx := reg & 15
	if bitsW >= s.WordBits {
		s.Regs[idx] = SymVal{Conc: c, Sym: sym}
		return
	}
	if bitsW == 32 && s.WordBits == 64 {
		s.Regs[idx] = SymVal{Conc: c, Sym: s.Arena.Un(EZExt, 64, sym)}
		return
	}
	// 8-bit or 16-bit low write preserves upper bits.
	full := s.Regs[idx]
	nc := (full.Conc &^ m) | c
	cleared := s.Arena.Bin(EAnd, s.WordBits, full.Sym, s.Arena.Const(s.WordBits, ^m))
	ins := s.Arena.Un(EZExt, s.WordBits, sym)
	s.Regs[idx] = SymVal{Conc: nc, Sym: s.Arena.Bin(EOr, s.WordBits, cleared, ins)}
}

// calcEA computes both concrete and symbolic effective addresses for a memory operand.
func (s *ExecState) calcEA(op x86.Operand, nextPC uint64, addrSize uint8) SymVal {
	wb := s.WordBits
	var conc uint64
	var sym ExprID

	if op.RIPRel {
		conc = uint64(int64(nextPC) + op.Disp)
		sym = s.Arena.Const(wb, conc)
	} else {
		conc = uint64(op.Disp)
		sym = s.Arena.Const(wb, conc)
		if op.Base != x86.RegNone {
			b := s.Regs[op.Base&15]
			conc += b.Conc
			sym = s.Arena.Bin(EAdd, wb, sym, b.Sym)
		}
		if op.Index != x86.RegNone {
			ix := s.Regs[op.Index&15]
			scale := uint64(op.Scale)
			if scale == 0 {
				scale = 1
			}
			conc += ix.Conc * scale
			term := ix.Sym
			if scale > 1 {
				term = s.Arena.Bin(EMul, wb, term, s.Arena.Const(wb, scale))
			}
			sym = s.Arena.Bin(EAdd, wb, sym, term)
		}
	}

	if addrSize == 4 && wb == 64 {
		conc &= 0xFFFFFFFF
		sym = s.Arena.Un(EZExt, 64, s.Arena.Un(ETrunc, 32, sym))
	} else if !s.Is64 {
		conc &= 0xFFFFFFFF
	}
	return SymVal{Conc: conc, Sym: sym}
}

func (s *ExecState) readOp(op x86.Operand, nextPC uint64, addrSize uint8) SymVal {
	sz := op.Size
	if sz == 0 {
		sz = s.WordSize
	}
	switch op.Kind {
	case x86.OperReg:
		return s.readReg(op.Reg, sz)
	case x86.OperImm:
		bitsW := sz * 8
		v := op.Imm & MaskFor(bitsW)
		return SymVal{Conc: v, Sym: s.Arena.Const(bitsW, v)}
	case x86.OperMem:
		ea := s.calcEA(op, nextPC, addrSize)
		return s.readMem(ea.Conc, ea.Sym, sz, op.Seg)
	default:
		return SymVal{Conc: 0, Sym: s.Arena.Const(sz*8, 0)}
	}
}

func (s *ExecState) writeOp(op x86.Operand, nextPC uint64, addrSize uint8, val SymVal) {
	sz := op.Size
	if sz == 0 {
		sz = s.WordSize
	}
	switch op.Kind {
	case x86.OperReg:
		s.writeReg(op.Reg, sz, val)
	case x86.OperMem:
		ea := s.calcEA(op, nextPC, addrSize)
		s.writeMem(ea.Conc, ea.Sym, sz, op.Seg, val)
	}
}

// Flag update helpers matching x86/cpu.go semantics exactly.
func setParityBit(v uint64) uint64 {
	if bits.OnesCount8(uint8(v))%2 == 0 {
		return x86.FlagPF
	}
	return 0
}

func (s *ExecState) setFlagsLogic(res uint64, bitsW uint8, resSym ExprID) {
	m := MaskFor(bitsW)
	res &= m
	signBit := uint64(1) << (bitsW - 1)
	f := s.Flags &^ (x86.FlagCF | x86.FlagPF | x86.FlagAF | x86.FlagZF | x86.FlagSF | x86.FlagOF)
	if res == 0 {
		f |= x86.FlagZF
	}
	if (res & signBit) != 0 {
		f |= x86.FlagSF
	}
	f |= setParityBit(res)
	s.Flags = f
	s.SymF = symFlagState{
		valid:   true,
		isLogic: true,
		width:   bitsW,
		lhs:     resSym,
		rhs:     s.Arena.Const(bitsW, 0),
		res:     resSym,
	}
}

func (s *ExecState) setFlagsAdd(a, b, cin uint64, bitsW uint8, aSym, bSym, resSym ExprID) uint64 {
	m := MaskFor(bitsW)
	a &= m
	b &= m
	res := (a + b + cin) & m
	signBit := uint64(1) << (bitsW - 1)
	var cf bool
	if bitsW == 64 {
		sum1, c1 := bits.Add64(a, b, 0)
		_, c2 := bits.Add64(sum1, cin, 0)
		cf = (c1 | c2) != 0
	} else {
		cf = (a + b + cin) > m
	}
	of := ((^(a ^ b)) & (a ^ res) & signBit) != 0
	af := ((a ^ b ^ res) & 0x10) != 0

	f := s.Flags &^ (x86.FlagCF | x86.FlagPF | x86.FlagAF | x86.FlagZF | x86.FlagSF | x86.FlagOF)
	if cf {
		f |= x86.FlagCF
	}
	if res == 0 {
		f |= x86.FlagZF
	}
	if (res & signBit) != 0 {
		f |= x86.FlagSF
	}
	if of {
		f |= x86.FlagOF
	}
	if af {
		f |= x86.FlagAF
	}
	f |= setParityBit(res)
	s.Flags = f

	var cfSym ExprID
	if cin == 0 {
		cfSym = s.Arena.Cmp(x86.CC_B, 8, resSym, aSym)
	}
	s.SymF = symFlagState{
		valid: true,
		width: bitsW,
		lhs:   resSym,
		rhs:   s.Arena.Const(bitsW, 0),
		res:   resSym,
		cfSym: cfSym,
	}
	return res
}

func (s *ExecState) setFlagsSub(a, b, bin uint64, bitsW uint8, aSym, bSym, resSym ExprID) uint64 {
	m := MaskFor(bitsW)
	a &= m
	b &= m
	res := (a - b - bin) & m
	signBit := uint64(1) << (bitsW - 1)
	var cf bool
	if bitsW == 64 {
		d1, c1 := bits.Sub64(a, b, 0)
		_, c2 := bits.Sub64(d1, bin, 0)
		cf = (c1 | c2) != 0
	} else {
		cf = a < b+bin
	}
	of := ((a ^ b) & (a ^ res) & signBit) != 0
	af := ((a ^ b ^ res) & 0x10) != 0

	f := s.Flags &^ (x86.FlagCF | x86.FlagPF | x86.FlagAF | x86.FlagZF | x86.FlagSF | x86.FlagOF)
	if cf {
		f |= x86.FlagCF
	}
	if res == 0 {
		f |= x86.FlagZF
	}
	if (res & signBit) != 0 {
		f |= x86.FlagSF
	}
	if of {
		f |= x86.FlagOF
	}
	if af {
		f |= x86.FlagAF
	}
	f |= setParityBit(res)
	s.Flags = f

	var cfSym ExprID
	if bin == 0 {
		cfSym = s.Arena.Cmp(x86.CC_B, 8, aSym, bSym)
		s.SymF = symFlagState{
			valid: true,
			isSub: true,
			width: bitsW,
			lhs:   aSym,
			rhs:   bSym,
			res:   resSym,
			cfSym: cfSym,
		}
	} else {
		s.SymF = symFlagState{
			valid: true,
			width: bitsW,
			lhs:   resSym,
			rhs:   s.Arena.Const(bitsW, 0),
			res:   resSym,
		}
	}
	return res
}

func (s *ExecState) setFlagsIncDec(a, res uint64, isInc bool, bitsW uint8, resSym ExprID) {
	m := MaskFor(bitsW)
	a &= m
	res &= m
	signBit := uint64(1) << (bitsW - 1)
	var of bool
	if isInc {
		of = a == (signBit - 1)
	} else {
		of = a == signBit
	}
	af := ((a ^ 1 ^ res) & 0x10) != 0
	// INC/DEC preserve CF!
	f := s.Flags &^ (x86.FlagPF | x86.FlagAF | x86.FlagZF | x86.FlagSF | x86.FlagOF)
	if res == 0 {
		f |= x86.FlagZF
	}
	if (res & signBit) != 0 {
		f |= x86.FlagSF
	}
	if of {
		f |= x86.FlagOF
	}
	if af {
		f |= x86.FlagAF
	}
	f |= setParityBit(res)
	s.Flags = f
	s.SymF = symFlagState{
		valid: true,
		width: bitsW,
		lhs:   resSym,
		rhs:   s.Arena.Const(bitsW, 0),
		res:   resSym,
		cfSym: s.SymF.cfSym,
	}
}

func (s *ExecState) evalCCConc(cc uint8) bool {
	f := s.Flags
	cf := (f & x86.FlagCF) != 0
	pf := (f & x86.FlagPF) != 0
	zf := (f & x86.FlagZF) != 0
	sf := (f & x86.FlagSF) != 0
	of := (f & x86.FlagOF) != 0
	switch cc & 0x0F {
	case x86.CC_O:
		return of
	case x86.CC_NO:
		return !of
	case x86.CC_B:
		return cf
	case x86.CC_AE:
		return !cf
	case x86.CC_E:
		return zf
	case x86.CC_NE:
		return !zf
	case x86.CC_BE:
		return cf || zf
	case x86.CC_A:
		return !cf && !zf
	case x86.CC_S:
		return sf
	case x86.CC_NS:
		return !sf
	case x86.CC_P:
		return pf
	case x86.CC_NP:
		return !pf
	case x86.CC_L:
		return sf != of
	case x86.CC_GE:
		return sf == of
	case x86.CC_LE:
		return zf || (sf != of)
	case x86.CC_G:
		return !zf && (sf == of)
	}
	return false
}

// evalCCSym builds a symbolic 8-bit 0/1 ExprID for condition code cc, folding to
// EConst(8, 0/1) immediately when the underlying comparison is an opaque predicate
// (constant/reflexive).
func (s *ExecState) evalCCSym(cc uint8) ExprID {
	cc &= 0x0F
	concVal := uint64(0)
	if s.evalCCConc(cc) {
		concVal = 1
	}
	if !s.SymF.valid {
		return s.Arena.Const(8, concVal)
	}
	if s.SymF.isSub {
		return s.Arena.Cmp(cc, 8, s.SymF.lhs, s.SymF.rhs)
	}
	if s.SymF.isLogic {
		// After TEST/AND/OR/XOR: CF=0, OF=0, ZF=(res==0), SF=(res<0 signed).
		switch cc {
		case x86.CC_O, x86.CC_B:
			return s.Arena.Const(8, 0)
		case x86.CC_NO, x86.CC_AE:
			return s.Arena.Const(8, 1)
		case x86.CC_E, x86.CC_BE:
			return s.Arena.Cmp(x86.CC_E, 8, s.SymF.res, s.Arena.Const(s.SymF.width, 0))
		case x86.CC_NE, x86.CC_A:
			return s.Arena.Cmp(x86.CC_NE, 8, s.SymF.res, s.Arena.Const(s.SymF.width, 0))
		case x86.CC_S, x86.CC_L:
			return s.Arena.Cmp(x86.CC_L, 8, s.SymF.res, s.Arena.Const(s.SymF.width, 0))
		case x86.CC_NS, x86.CC_GE:
			return s.Arena.Cmp(x86.CC_GE, 8, s.SymF.res, s.Arena.Const(s.SymF.width, 0))
		case x86.CC_LE:
			return s.Arena.Cmp(x86.CC_LE, 8, s.SymF.res, s.Arena.Const(s.SymF.width, 0))
		case x86.CC_G:
			return s.Arena.Cmp(x86.CC_G, 8, s.SymF.res, s.Arena.Const(s.SymF.width, 0))
		default:
			return s.Arena.Cmp(cc, 8, s.SymF.res, s.Arena.Const(s.SymF.width, 0))
		}
	}
	// After ADD/INC/DEC/SHL/SHR/BT etc.
	if (cc == x86.CC_B || cc == x86.CC_AE) && s.SymF.cfSym != ExprInvalid {
		if cc == x86.CC_B {
			return s.SymF.cfSym
		}
		return s.Arena.Cmp(x86.CC_E, 8, s.SymF.cfSym, s.Arena.Const(8, 0))
	}
	if s.SymF.res != ExprInvalid {
		if _, ok := s.Arena.IsConst(s.SymF.res); ok {
			return s.Arena.Const(8, concVal)
		}
		switch cc {
		case x86.CC_E, x86.CC_NE, x86.CC_S, x86.CC_NS:
			return s.Arena.Cmp(cc, 8, s.SymF.res, s.Arena.Const(s.SymF.width, 0))
		}
	}
	return s.Arena.Const(8, concVal)
}

// pushSym pushes a WordSize value onto the native stack (RSP/ESP).
func (s *ExecState) pushSym(v SymVal) {
	sp := s.Regs[x86.RSP]
	newSPConc := (sp.Conc - uint64(s.WordSize)) & MaskFor(s.WordBits)
	newSPSym := s.Arena.Bin(ESub, s.WordBits, sp.Sym, s.Arena.Const(s.WordBits, uint64(s.WordSize)))
	s.Regs[x86.RSP] = SymVal{Conc: newSPConc, Sym: newSPSym}
	s.writeMem(newSPConc, newSPSym, s.WordSize, x86.SegSS, v)
}

// popSym pops a WordSize value from the native stack (RSP/ESP).
func (s *ExecState) popSym() SymVal {
	sp := s.Regs[x86.RSP]
	val := s.readMem(sp.Conc, sp.Sym, s.WordSize, x86.SegSS)
	newSPConc := (sp.Conc + uint64(s.WordSize)) & MaskFor(s.WordBits)
	newSPSym := s.Arena.Bin(EAdd, s.WordBits, sp.Sym, s.Arena.Const(s.WordBits, uint64(s.WordSize)))
	s.Regs[x86.RSP] = SymVal{Conc: newSPConc, Sym: newSPSym}
	return val
}

// probeVMRoles runs a fast pure-concrete x86.CPU pass from Cand.EntryRVA to discover:
//   - HBaseReg: architectural register equal to indirect target PC across VM dispatches
//   - VSPReg: stack-pointing register != RSP that changes across handlers
//   - VIPReg: PE-image-pointing register advancing monotonically (+ or -) across handlers
//   - KeyReg: remaining non-constant rolling-key register
//   - CtxBase: stable native RSP/ESP value while inside the VM
//   - ptrRegs bitmask: argument register(s) whose concrete value was dereferenced as an
//     unmapped pointer (used to redirect pointer args like `func_hash_buf(ptr, len)` into ArgBufBase!)
func (s *ExecState) probeVMRoles() (VMContextRoles, uint32) {
	roles := s.Roles
	probeStack := make([]byte, len(s.StackMem))
	copy(probeStack, s.StackMem)
	cpu := newLightCPU(s.Img, s.DecCache, s.StackBase, probeStack)
	for i := 0; i < 16; i++ {
		cpu.Regs[i] = s.Regs[i].Conc
	}
	cpu.Flags = s.Flags
	cpu.RIP = s.PC

	// Detect if any small initial seed reg value gets dereferenced as a memory address.
	var ptrRegs uint32
	numRegs := 16
	if !s.Is64 {
		numRegs = 8
	}
	cpu.OnMemRead = func(_ *x86.CPU, addr uint64, _ uint8) (uint64, bool) {
		if addr < 0x1000 {
			for r := 0; r < numRegs; r++ {
				if r == x86.RSP || r == x86.RBP {
					continue
				}
				seed := s.Regs[r].Conc
				if seed >= 0x100 && seed < 0x1000 && addr >= seed && addr < seed+0x40 {
					ptrRegs |= 1 << r
					return uint64('A'), true
				}
			}
			// Also check x86 stack arg1 (0x13).
			if !s.Is64 && addr >= 0x13 && addr < 0x53 {
				ptrRegs |= 1 << 16
				return uint64('A'), true
			}
		}
		return 0, false
	}

	type dispatchEv struct {
		pc   uint64
		regs [16]uint64
	}
	var events []dispatchEv
	lastInd := false

	// Collect enough indirect dispatches across handlers (not capped at 40 — `vm_entry`
	// and early trampolines can have 20-35 indirect jumps before real VM handlers start!).
	const maxProbe = 60000
	for st := 0; st < maxProbe && cpu.RIP != roles.RetSentinel && len(events) < 250; st++ {
		pc := cpu.RIP
		if !s.Img.InImage(pc) {
			break
		}
		if lastInd {
			lastInd = false
			if s.isVMPVA(pc) {
				events = append(events, dispatchEv{pc: pc, regs: cpu.Regs})
			}
		}
		inst, err := cpu.Step()
		if err != nil {
			break
		}
		if s.isVMPVA(pc) {
			if (inst.Op == x86.OpJMP && inst.NumOps >= 1 && inst.Ops[0].Kind != x86.OperRel) || inst.Op == x86.OpRET {
				lastInd = true
			}
		}
	}

	if len(events) < 3 {
		return roles, ptrRegs
	}

	// 1. Identify HBaseReg: the register equal to event.pc across the MOST UNIQUE
	//    VMP handler PCs! (Using unique PCs instead of raw count eliminates internal
	//    LUT loop registers that jump to the same 1-4 loop-back PCs 100+ times!)
	startIdx := 0
	if len(events) > 25 {
		startIdx = 5
	}
	var hbUniq [16]map[uint64]bool
	var hbCnt [16]int
	for r := 0; r < numRegs; r++ {
		hbUniq[r] = make(map[uint64]bool, 32)
	}
	for _, ev := range events[startIdx:] {
		for r := 0; r < numRegs; r++ {
			if ev.regs[r] == ev.pc {
				hbCnt[r]++
				hbUniq[r][ev.pc] = true
			}
		}
	}
	hbase := -1
	bestScore := 0
	for r := 0; r < numRegs; r++ {
		u := len(hbUniq[r])
		if u < 3 {
			continue
		}
		score := u*100 + hbCnt[r]
		if score > bestScore {
			bestScore = score
			hbase = r
		}
	}
	if hbase < 0 {
		// Fallback to raw count if fewer than 3 unique PCs were seen (very tiny VM func).
		bestHB := 1
		for r := 0; r < numRegs; r++ {
			if hbCnt[r] > bestHB {
				bestHB = hbCnt[r]
				hbase = r
			}
		}
	}
	if hbase < 0 {
		return roles, ptrRegs
	}

	var hEntries []dispatchEv
	for _, ev := range events[startIdx:] {
		if ev.regs[hbase] == ev.pc {
			hEntries = append(hEntries, ev)
		}
	}
	if len(hEntries) < 3 {
		return roles, ptrRegs
	}

	// 2. Determine stable CtxBase (RSP/ESP across handler entries).
	spCounts := make(map[uint64]int, 8)
	for _, ev := range hEntries {
		spCounts[ev.regs[x86.RSP]]++
	}
	var ctxBase uint64
	bestSPCnt := 0
	for spVal, cnt := range spCounts {
		if cnt > bestSPCnt {
			bestSPCnt = cnt
			ctxBase = spVal
		}
	}

	// Filter hEntries to only genuine handler entries at ctxBase (excluding entry/exit
	// stack transitions where RSP hasn't settled to VMContext yet!).
	var cleanEntries []dispatchEv
	for _, ev := range hEntries {
		if ev.regs[x86.RSP] == ctxBase {
			cleanEntries = append(cleanEntries, ev)
		}
	}
	if len(cleanEntries) >= 3 {
		hEntries = cleanEntries
	}

	// 3. Identify VSPReg: non-RSP register pointing inside stack range [StackBase, InitSP+0x40]
	//    that varies across handlers (or stays near ctxBase if few pushes occurred yet).
	vspReg := -1
	bestVSPScore := -1
	for r := 0; r < numRegs; r++ {
		if r == x86.RSP || r == hbase {
			continue
		}
		inStack := 0
		uniq := make(map[uint64]bool, len(hEntries))
		for _, ev := range hEntries {
			v := ev.regs[r]
			if v >= s.StackBase && v <= roles.InitSP+0x100 {
				inStack++
				uniq[v] = true
			}
		}
		if inStack >= (len(hEntries)*3)/4 {
			score := inStack*10 + len(uniq)*5
			if score > bestVSPScore {
				bestVSPScore = score
				vspReg = r
			}
		}
	}

	// 4. Identify VIPReg: register pointing inside PE image (not HBase, not VSP, not RSP)
	//    that advances monotonically (either forward or backward by small steps 1..16 bytes).
	vipReg := -1
	backward := false
	bestVIPScore := 0
	for r := 0; r < numRegs; r++ {
		if r == x86.RSP || r == hbase || r == vspReg {
			continue
		}
		inImg := 0
		fwdSteps := 0
		bwdSteps := 0
		for i, ev := range hEntries {
			if s.Img.InImage(ev.regs[r]) {
				inImg++
			}
			if i > 0 {
				d := int64(ev.regs[r]) - int64(hEntries[i-1].regs[r])
				if d > 0 && d <= 32 {
					fwdSteps++
				} else if d < 0 && d >= -32 {
					bwdSteps++
				}
			}
		}
		if inImg >= (len(hEntries)*3)/4 && (fwdSteps > 0 || bwdSteps > 0) {
			dom := fwdSteps
			isBwd := false
			if bwdSteps > dom {
				dom = bwdSteps
				isBwd = true
			}
			score := inImg*4 + dom*10
			if score > bestVIPScore {
				bestVIPScore = score
				vipReg = r
				backward = isBwd
			}
		}
	}

	// 5. Identify KeyReg (best-effort): non-special reg changing on most handler entries.
	keyReg := -1
	bestKeyChanges := 0
	for r := 0; r < numRegs; r++ {
		if r == x86.RSP || r == hbase || r == vspReg || r == vipReg {
			continue
		}
		changes := 0
		for i := 1; i < len(hEntries); i++ {
			if hEntries[i].regs[r] != hEntries[i-1].regs[r] {
				changes++
			}
		}
		if changes > bestKeyChanges {
			bestKeyChanges = changes
			keyReg = r
		}
	}

	roles.Valid = true
	roles.HBaseReg = hbase
	roles.VSPReg = vspReg
	roles.VIPReg = vipReg
	roles.KeyReg = keyReg
	roles.Backward = backward
	roles.CtxBase = ctxBase
	return roles, ptrRegs
}

// recordVMContextSlots inspects SymMem around CtxBase at the first VM handler entry
// to map each VMContext slot offset back to the architectural GPR whose ERegIn was
// pushed into it during vm_entry!
func (s *ExecState) recordVMContextSlots() {
	if !s.Roles.Valid || s.Roles.CtxBase == 0 {
		return
	}
	// Record architectural VMContext slot mapping at vm_entry AND update if needed.
	// CRITICAL: In VMP 3.12, `vm_entry` pushes all native registers onto the stack and then
	// allocates `VMContext` (size ~0x100..0x240 bytes) BELOW the pushed regs, so the pushed
	// native GPRs sit on the VSP stack (`CtxBase + 0x200..0x2a0`), NOT inside the VMContext
	// scratch slots `[CtxBase + 0x00..0x180]`!
	// Inside the VM, `vPopReg` moves native GPRs into `[CtxBase + slotOff]` (`0x00..0x180`)
	// where they STAY across basic blocks!
	// Therefore, `SlotToReg` must track BOTH:
	//   - the initial pushed registers (if still on stack), AND
	//   - every VMContext slot `[CtxBase + 0x00..0x180]` that receives a native `ERegIn(w, r)`!
	// We capture this dynamically whenever a write into `[CtxBase..CtxBase+0x2a0]` writes a pure `ERegIn`!
	for addr, ent := range s.SymMem {
		if ent.sz != s.WordSize {
			continue
		}
		off := int64(addr) - int64(s.Roles.CtxBase)
		if off < 0 || off > 0x2c0 {
			continue
		}
		e := s.Arena.Get(ent.sym)
		if e.Op == ERegIn && e.Width == s.WordBits {
			// Prefer the lower-offset VMContext slot (`off < 0x180`) over the initial push area (`off >= 0x180`)!
			if off < 0x180 {
				// Remove any old push-area mapping for this same register so each GPR maps to its live VMContext slot!
				for oldOff, oldReg := range s.Roles.SlotToReg {
					if oldReg == e.Aux && oldOff >= 0x180 {
						delete(s.Roles.SlotToReg, oldOff)
					}
				}
				s.Roles.SlotToReg[off] = e.Aux
			} else if _, exists := s.Roles.SlotToReg[off]; !exists {
				// Only add push-area mapping if this reg doesn't already have a VMContext slot.
				hasVM := false
				for oldOff, oldReg := range s.Roles.SlotToReg {
					if oldReg == e.Aux && oldOff < 0x180 {
						hasVM = true
						break
					}
				}
				if !hasVM {
					s.Roles.SlotToReg[off] = e.Aux
				}
			}
		}
	}
}

// TraceBlock traces one basic block from the current ExecState (Mutation, Virtualization,
// or Ultra) until reaching a clean terminator:
//   - ExitRet: function returned cleanly to Roles.RetSentinel
//   - ExitCondBr: native conditional branch (`jcc`) OR VMP branchless conditional `vJmp`
//     with non-constant symbolic Cond and cloned TrueState/FalseState ready for CFG worklist
//   - ExitJmp: unconditional VM `vJmp` to a new VIP (when CFG split is warranted)
//   - ExitCall: native CALL or VM `vExit` -> native callee -> return/VM re-entry
//   - ExitIndirect / ExitStepLimit / ExitError
func (s *ExecState) TraceBlock(maxSteps int) *BlockTrace {
	if maxSteps <= 0 {
		maxSteps = 250000
	}
	startKey := s.CurrentKey()
	tr := &BlockTrace{
		StartKey: startKey,
	}

	isVirtLike := s.Cand.Kind == KindVirt || s.Cand.Kind == KindUltra
	lastWasIndirect := false
	prevVIP := uint64(0)
	if s.InVM && s.Roles.Valid && s.Roles.VIPReg >= 0 {
		prevVIP = s.Regs[s.Roles.VIPReg].Conc
	}
	seenTraceVIP := make(map[uint64]bool, 32)
	if prevVIP != 0 {
		seenTraceVIP[prevVIP] = true
	}

	finish := func(kind BlockExitKind, err error) *BlockTrace {
		tr.ExitKind = kind
		tr.EndPC = s.PC
		tr.Stmts = append([]IRStmt(nil), s.Stmts...)
		tr.OutRegs = s.ExtractVMOutRegs()
		tr.HandlerCount = s.HandlerCount
		tr.LUTSynthCount = s.LUTSynthCount
		tr.Err = err
		return tr
	}

	for step := 0; step < maxSteps; step++ {
		tr.Steps = step
		pc := s.PC

		// 1. Clean function return check.
		if pc == s.Roles.RetSentinel {
			s.InVM = false
			spDelta := int64(s.Regs[x86.RSP].Conc) - int64(s.Roles.InitSP+uint64(s.WordSize))
			if spDelta > 0 && spDelta < 0x10000 {
				tr.StackPop = uint16(spDelta)
			}
			return finish(ExitRet, nil)
		}

		// 2. Check for external/unmapped call target (e.g. direct jump/call to synthetic WinEnv IAT
		//    stub inside mutated VMP code like `0x7ff0...`, or indirect call to a `.vmpiat` Hint/Name RVA,
		//    or indirect vtable/function-pointer call that concretely evaluated to 0/small seed!).
		if !s.Img.InImage(pc) {
			retSlot := s.readConcMem(s.Regs[x86.RSP].Conc, s.WordSize)
			if retSlot != 0 && (retSlot == s.Roles.RetSentinel || s.Img.InImage(retSlot)) &&
				pc != s.Roles.RetSentinel {
				s.popSym()
				return s.emitCallExit(tr, retSlot, pc, ExprInvalid, ExprInvalid, true)
			}
			return finish(ExitError, fmt.Errorf("execution left PE image to 0x%x", pc))
		}

		// 3. VM handler boundary detection (when executing a Virt/Ultra function).
		if isVirtLike && s.Roles.Valid && lastWasIndirect {
			lastWasIndirect = false
			if s.isVMPVA(pc) && s.Roles.HBaseReg >= 0 && s.Regs[s.Roles.HBaseReg].Conc == pc {
				// Reached a VM handler entry!
				if !s.InVM {
					s.InVM = true
					if s.Roles.CtxBase == 0 {
						s.Roles.CtxBase = s.Regs[x86.RSP].Conc
					}
					s.recordVMContextSlots()
					if s.Roles.VIPReg >= 0 {
						prevVIP = s.Regs[s.Roles.VIPReg].Conc
					}
				} else {
					// Finishing the previous handler: check if it was a LUT handler needing Möbius synthesis!
					if s.handlerActive {
						s.maybeSynthesizeCompletedHandler(pc)
					}
					// During early handlers (first 30 handlers after vm_entry), refresh VMContext SlotToReg
					// as `vPopReg` moves the pushed native GPRs into their permanent `[CtxBase + 0..0x180]` slots!
					if s.HandlerCount < 35 {
						s.recordVMContextSlots()
					}
					// Check for conditional or back-edge `vJmp`!
					if s.Roles.VIPReg >= 0 {
						curVIP := s.Regs[s.Roles.VIPReg]
						if splitTrace := s.checkVMJumpSplit(tr, curVIP, prevVIP, pc, seenTraceVIP); splitTrace != nil {
							return splitTrace
						}
						if s.Img.InImage(curVIP.Conc) {
							seenTraceVIP[curVIP.Conc] = true
							prevVIP = curVIP.Conc
						}
					}
				}
				s.HandlerCount++
				s.beginHandlerTracking(pc)
			} else if s.InVM && !s.isVMPVA(pc) {
				// vExit! Execution left VMP into original code (e.g. external CALL trampoline or function epilogue).
				if s.handlerActive {
					s.maybeSynthesizeCompletedHandler(pc)
					s.handlerActive = false
				}
				s.InVM = false
				// Check whether vExit is performing an external native CALL (return address on stack
				// points back into original code / VM re-entry stub rather than RetSentinel!).
				if callTrace := s.checkVExitCall(tr, pc); callTrace != nil {
					return callTrace
				}
			}
		}

		// 4. Decode instruction via shared DecodeCache.
		inst, ok := s.DecCache.DecodeAt(pc)
		if !ok || inst.Op == x86.OpInvalid || inst.Len == 0 {
			return finish(ExitError, fmt.Errorf("decode failed at 0x%x", pc))
		}
		nextPC := pc + uint64(inst.Len)

		// Track backward branches inside a VM handler to detect nibble-table LUT loops.
		if s.handlerActive {
			s.handlerSteps++
		}

		// 5. Handle control-flow terminators that split CFG blocks.
		switch inst.Op {
		case x86.OpSYSCALL:
			// Direct inline `syscall` instruction (used in VMP anti-debug / spoofer direct syscalls).
			s.writeReg(x86.RAX, 8, SymVal{Conc: 0, Sym: s.Arena.Const(64, 0)})
			s.PC = nextPC
			s.TotalSteps++
			continue

		case x86.OpINT3, x86.OpUD2, x86.OpINT:
			// MSVC/VMP unreachable noreturn trap (e.g. __fastfail `int 0x29`, `int3`, `ud2`).
			// Terminate this dead trap path cleanly as ExitRet so it doesn't poison the entire CFG!
			return finish(ExitRet, nil)

		case x86.OpJCC:
			target := uint64(int64(nextPC) + inst.Ops[0].Disp)
			condSym := s.evalCCSym(inst.CC)
			takenConc := s.evalCCConc(inst.CC)

			// Inside VMP VM code (either during vm_entry prologue OR inside VM handlers),
			// native Jcc instructions are ALWAYS opaque predicates, stack-alignment checks,
			// or LUT loop counters — NEVER user conditional branches (user branches inside
			// VMP Virt/Ultra happen via branchless `vJmp`!).
			// Only split native Jcc for Mutation (`KindMut`) or native code outside VMP!
			shouldSplitJcc := !s.InVM && !(isVirtLike && s.isVMPVA(pc))
			if shouldSplitJcc {
				if _, isConst := s.Arena.IsConst(condSym); !isConst {
					trueSt := s.Snapshot()
					trueSt.PC = target
					falseSt := s.Snapshot()
					falseSt.PC = nextPC

					tr.Cond = condSym
					tr.TrueKey = target
					tr.FalseKey = nextPC
					tr.TrueState = trueSt
					tr.FalseState = falseSt
					return finish(ExitCondBr, nil)
				}
			}
			if takenConc {
				if s.handlerActive && target < pc {
					s.handlerLoopBack++
				}
				s.PC = target
			} else {
				s.PC = nextPC
			}
			s.TotalSteps++
			continue

		case x86.OpCALL:
			// Inside VM handlers / entry trampolines, VMP uses `call` into .vmp* as a local
			// helper or `call next` PIC trick — inline those transparently!
			// Outside VMP (Mutation or after vExit), a CALL to a real function or IAT slot emits ExitCall!
			var targetConc uint64
			var indAddr, indVal ExprID
			isDirect := false
			isMemIAT := false
			if inst.Ops[0].Kind == x86.OperRel {
				targetConc = uint64(int64(nextPC) + inst.Ops[0].Disp)
				isDirect = true
			} else if inst.Ops[0].Kind == x86.OperMem {
				ea := s.calcEA(inst.Ops[0], nextPC, inst.AddrSize)
				val := s.readMem(ea.Conc, ea.Sym, s.WordSize, inst.Ops[0].Seg)
				targetConc = val.Conc
				indAddr = ea.Sym
				// Indirect call through an IAT slot (e.g. `call [rip+disp]` targeting `.vmpiat` / `.idata` / `.rdata`)
				// is ALWAYS an external API call, never a local VM helper!
				if s.isIATSlotVA(ea.Conc) {
					isMemIAT = true
				}
			} else {
				v := s.readOp(inst.Ops[0], nextPC, inst.AddrSize)
				targetConc = v.Conc
				indVal = v.Sym
			}

			// Inline if: (a) call nextPC (PIC), (b) inside VMP or targeting VMP (entry stub / helper),
			// or (c) we haven't entered VM yet on a Virt/Ultra entry stub — EXCEPT indirect IAT calls!
			isLocalStub := !isMemIAT && (targetConc == nextPC || s.isVMPVA(targetConc) || s.InVM || (isVirtLike && s.HandlerCount == 0 && s.isVMPVA(pc)))
			if !isLocalStub {
				// Fast-path recognize MSVC x64 `__chkstk` (`sub rsp, 0x10; mov [rsp], r10; ...; mov r11, gs:[0x10]`):
				// __chkstk preserves EVERY GPR (including RAX!) and simply probes stack pages. Treating it as a no-op
				// preserves RAX for the immediately following `sub rsp, rax` so large-frame C++ functions don't corrupt RSP!
				if isDirect && s.isChkstkHelper(targetConc) {
					s.PC = nextPC
					s.TotalSteps++
					continue
				}
				return s.emitCallExit(tr, nextPC, targetConc, indAddr, indVal, isDirect)
			}
			s.pushSym(SymVal{Conc: nextPC, Sym: s.Arena.Const(s.WordBits, nextPC)})
			s.PC = targetConc
			s.TotalSteps++
			continue

		case x86.OpJMP:
			if inst.Ops[0].Kind == x86.OperRel {
				target := uint64(int64(nextPC) + inst.Ops[0].Disp)
				if s.handlerActive && target < pc {
					s.handlerLoopBack++
				}
				s.PC = target
				s.TotalSteps++
				continue
			}
			// Indirect jump: could be VM handler dispatch (`jmp HBASE`), IAT tailcall (`jmp [iat]`),
			// or genuine symbolic indirect jump!
			var target SymVal
			var indAddr ExprID
			var memEA uint64
			if inst.Ops[0].Kind == x86.OperMem {
				ea := s.calcEA(inst.Ops[0], nextPC, inst.AddrSize)
				memEA = ea.Conc
				target = s.readMem(ea.Conc, ea.Sym, s.WordSize, inst.Ops[0].Seg)
				indAddr = ea.Sym
			} else {
				target = s.readOp(inst.Ops[0], nextPC, inst.AddrSize)
			}
			if !s.InVM && !s.isVMPVA(target.Conc) {
				// Tail-call through IAT slot (`jmp [iat]`) or external WinEnv stub (`0x7ff0...`).
				if indAddr != ExprInvalid && (s.isIATSlotVA(memEA) || !s.Img.InImage(target.Conc)) {
					return s.emitCallExit(tr, s.Roles.RetSentinel, 0, indAddr, ExprInvalid, false)
				}
				if !s.Img.InImage(target.Conc) && target.Conc >= 0x7000_0000 {
					return s.emitCallExit(tr, s.Roles.RetSentinel, target.Conc, ExprInvalid, target.Sym, true)
				}
				if !s.isVMPVA(pc) {
					if _, isConst := s.Arena.IsConst(target.Sym); !isConst {
						return finish(ExitIndirect, fmt.Errorf("symbolic indirect jmp at 0x%x: %s", pc, s.Arena.Format(target.Sym)))
					}
				}
			}
			lastWasIndirect = true
			s.PC = target.Conc
			s.TotalSteps++
			continue

		case x86.OpRET:
			retAddr := s.popSym()
			var imm16 uint16
			if inst.NumOps >= 1 && inst.Ops[0].Kind == x86.OperImm {
				imm16 = uint16(inst.Ops[0].Imm)
				sp := s.Regs[x86.RSP]
				s.Regs[x86.RSP] = SymVal{
					Conc: (sp.Conc + uint64(imm16)) & MaskFor(s.WordBits),
					Sym:  s.Arena.Bin(EAdd, s.WordBits, sp.Sym, s.Arena.Const(s.WordBits, uint64(imm16))),
				}
			}
			if retAddr.Conc == s.Roles.RetSentinel {
				s.PC = s.Roles.RetSentinel
				s.InVM = false
				spDelta := int64(s.Regs[x86.RSP].Conc) - int64(s.Roles.InitSP+uint64(s.WordSize))
				if spDelta > 0 && spDelta < 0x10000 {
					tr.StackPop = uint16(spDelta)
				} else {
					tr.StackPop = imm16
				}
				return finish(ExitRet, nil)
			}
			lastWasIndirect = true
			s.PC = retAddr.Conc
			s.TotalSteps++
			continue
		}

		// 6. Execute non-branch instruction on both concrete and symbolic lanes!
		if err := s.stepDual(inst, pc, nextPC); err != nil {
			return finish(ExitError, err)
		}
		s.TotalSteps++
	}

	return finish(ExitStepLimit, fmt.Errorf("step limit (%d) exceeded at 0x%x", maxSteps, s.PC))
}

// beginHandlerTracking snapshots concrete state at a VM handler entry so that if the
// handler turns out to be a Complexity>=20 nibble-table LUT loop, we can synthesize
// its exact linear-MBA semantics via O(1) Fast Möbius Transform!
func (s *ExecState) beginHandlerTracking(pc uint64) {
	s.handlerActive = true
	s.handlerStartPC = pc
	for i := 0; i < 16; i++ {
		s.handlerStartRegs[i] = s.Regs[i].Conc
	}
	s.handlerStartFl = s.Flags
	if s.Roles.VSPReg >= 0 {
		s.handlerStartVSP = s.Regs[s.Roles.VSPReg].Conc
	} else {
		s.handlerStartVSP = 0
	}
	if len(s.handlerSnapStack) != len(s.StackMem) {
		s.handlerSnapStack = make([]byte, len(s.StackMem))
	}
	copy(s.handlerSnapStack, s.StackMem)
	if len(s.ExtraMem) > 0 {
		s.handlerSnapExtra = make(map[uint64]byte, len(s.ExtraMem))
		for k, v := range s.ExtraMem {
			s.handlerSnapExtra[k] = v
		}
	} else {
		s.handlerSnapExtra = nil
	}
	// Snapshot pre-handler symbolic entries across the full VM stack/VMContext frame
	// so in-place LUT outputs (which may write to [vsp1] OR [VMContext + slot]) never
	// clobber inputs read from [vsp0 + off] or [VMContext + off]!
	if s.handlerStartVSP != 0 {
		if s.handlerSnapSym == nil {
			s.handlerSnapSym = make(map[uint64]symMemEntry, 64)
		} else {
			clear(s.handlerSnapSym)
		}
		lo := s.Roles.InitSP - 0x600
		if lo < s.StackBase {
			lo = s.StackBase
		}
		hi := s.Roles.InitSP + 0x80
		for addr, ent := range s.SymMem {
			if addr >= lo && addr <= hi {
				s.handlerSnapSym[addr] = ent
			}
		}
	}
	s.handlerReads = s.handlerReads[:0]
	s.handlerWrites = s.handlerWrites[:0]
	if s.handlerReadSeen != nil {
		clear(s.handlerReadSeen)
	}
	if s.handlerWriteSeen != nil {
		clear(s.handlerWriteSeen)
	}
	s.handlerSteps = 0
	s.handlerTableVA = 0
	s.handlerSymTableHit = false
	s.handlerLoopBack = 0
}

// maybeSynthesizeCompletedHandler checks whether the just-finished VM handler executed a
// nibble-LUT loop (identified by >= 6 loop back-edges, >= 350 steps, OR a symbolic read
// into a VMP table) and, if so, synthesizes its exact linear-MBA expression via LUTCache +
// Fast Möbius Transform and injects the clean ExprID into every written output slot!
func (s *ExecState) maybeSynthesizeCompletedHandler(endPC uint64) {
	if s.Roles.VSPReg < 0 || s.handlerStartVSP == 0 {
		return
	}
	// Collect distinct stack input slots read during this handler!
	// CRITICAL: Only run LUT synthesis on real LUT handlers (`handlerSteps >= 350`).
	// Also include EVERY read stack slot in [vsp0..vsp0+3*wsz] (even if its pre-handler value
	// was constant, because two slots like [vsp0+4] and [vsp0+8] can hold a symbolic or concrete
	// operand shifted out in-place!) — wait: ONLY exclude pure constant inputs if we have > 4
	// candidates; including constant VSP inputs that were actually read keeps k<=4 and prevents
	// H#13-style bugs where a 3-input LUT had 2 slots equal to `stack[+0xc] << 2` (which got
	// overwritten by `H#7` or mis-classified as const!).
	// Even more important: NEVER overwrite dead popped slots strictly below `vsp1`!
	// Look at H#7 -> H#13: `[vsp0+4]` and `[vsp0+8]` were BOTH `0x64` (`stack[+0xc] << 2` = `0x19 << 2`),
	// and H#7 wrote `out=0x18e754 (off=-152)` inside VMContext with constant `0x19`! THAT overwrote
	// the saved `stack[+0xc]` inside VMContext with constant `0x19`!!
	// WHY did H#7 overwrite VMContext `0x18e754`? Because `0x18e754` WASN'T computed from the LUT —
	// it was a copy of `stack[+0xc]` copied via normal `mov` into VMContext BEFORE the LUT loop!
	// When H#7 synthesized `out=0x18e754` as a function of `inOffs=[8,12]` (which were `stack[+4]`),
	// varying `inOffs` did NOT change `0x18e754`, so Möbius returned constant `coeffs=[25 0 0 0] => 0x19`
	// and WIPED the real symbolic `stack[+0xc]` stored at `0x18e754`!!
	//
	// GOLDEN RULE:
	// 1. ONLY replace `s.SymMem[outAddr]` with a synthesized Möbius formula when:
	//    (a) `outAddr` actually DEPENDED on at least one symbolic input (some `coeffs[mask] != 0` for `mask > 0`),
	//        OR `s.SymMem[outAddr]` was NOT already a clean non-constant symbolic expression!
	//        (Never let a constant-output Möbius fit clobber an independent symbolic move in the same handler!)
	// 2. Skip dead popped VSP slots (`outAddr < vsp1` unless `outAddr` is inside VMContext `[ctxLo..ctxLo+0x140]`)!
	if s.handlerSteps < 350 {
		return
	}

	vsp0 := s.handlerStartVSP
	vsp1 := s.Regs[s.Roles.VSPReg].Conc
	rspNow := s.Regs[x86.RSP].Conc
	wsz := s.WordSize
	stackLo := s.Roles.InitSP - 0x600
	if stackLo < s.StackBase {
		stackLo = s.StackBase
	}
	stackHi := s.Roles.InitSP + 0x80

	// CRITICAL: During a LUT handler, read operands from BOTH `SymMem` (pre-handler symbolic
	// slots) AND any read VSP slot `[vsp0 .. vsp0+3*wsz]` even if its pre-handler value was
	// `EConst` (e.g., `H#92` / `H#95` where `vsp0` holds a symbolic `rdx - 2` and `vsp0+8` holds
	// a constant like `1` or `-1` that the handler reads as an operand!). Wait: if a slot is
	// `EConst`, its value is fixed across inputs, so varying ONLY the symbolic slots is actually
	// EXACT — why did `H#92` fail? Because `rd.addr` at `vsp0` was read as `sz=8` when `vsp0`
	// held a 2-byte-misaligned address (`0x700000e7f6`), AND `inOffs=[0]` only had ONE slot while
	// `[vsp0+8]` (`0x700000e7fe`) was NOT included if its pre-handler symbol was stored at `+0` vs `+8`!
	// Even better: check `handlerSnapSym` for ANY non-const symbolic slot that overlaps ANY read
	// in `s.handlerReads` (even by sub-slice or unaligned overlap!).
	type slotInfo struct {
		addr uint64
		sz   uint8
		sym  ExprID
	}
	readSeen := make(map[uint64]bool, 8)
	var inputs []slotInfo
	for _, rd := range s.handlerReads {
		if rd.addr < stackLo || rd.addr > stackHi {
			continue
		}
		if rd.sz != wsz && !(s.Is64 && rd.sz == 4) {
			continue
		}
		if readSeen[rd.addr] {
			continue
		}
		sym, ok := s.getPreHandlerSym(rd.addr, rd.sz)
		if !ok {
			continue
		}
		if _, isC := s.Arena.IsConst(sym); isC {
			continue
		}
		readSeen[rd.addr] = true
		inputs = append(inputs, slotInfo{addr: rd.addr, sz: rd.sz, sym: sym})
	}
	if len(inputs) == 0 || len(inputs) > 4 {
		return
	}

	// Determine uniform operand size (prefer full WordSize if present).
	opSz := inputs[0].sz
	for _, inp := range inputs {
		if inp.sz > opSz {
			opSz = inp.sz
		}
	}
	opWidth := opSz * 8

	// Normalize input offsets relative to vsp0 and upgrade any smaller input symbols to opWidth.
	inOffs := make([]int64, len(inputs))
	inSyms := make([]ExprID, len(inputs))
	for i, inp := range inputs {
		inOffs[i] = int64(inp.addr) - int64(vsp0)
		sym := inp.sym
		if inp.sz < opSz {
			if fullSym, ok := s.getPreHandlerSym(inp.addr, opSz); ok {
				sym = fullSym
			} else {
				sym = s.Arena.Un(EZExt, opWidth, sym)
			}
		}
		inSyms[i] = sym
	}

	// Collect unique written output addresses at [vsp1], [vsp1+wsz], or inside VMContext [rspNow..rspNow+0x180].
	// IMPORTANT: Skip addresses strictly BELOW vsp1 unless inside VMContext (below vsp1 are dead
	// temporary stack slots from the handler's own pushes/pops, NOT live VSP outputs!), and
	// skip any scratch spill inside VMContext that lies below CtxBase (e.g. call return slots).
	writeSeen := make(map[uint64]bool, 8)
	var outAddrs []uint64
	ctxLo := rspNow
	if s.Roles.CtxBase != 0 {
		ctxLo = s.Roles.CtxBase
	}
	for _, wr := range s.handlerWrites {
		if wr.sz != opSz {
			continue
		}
		if wr.addr < stackLo || wr.addr > stackHi {
			continue
		}
		if writeSeen[wr.addr] {
			continue
		}
		inVSPTop := wr.addr == vsp1 || wr.addr == vsp1+uint64(wsz)
		inVMContext := wr.addr >= ctxLo && wr.addr < ctxLo+0x140
		if !inVSPTop && !inVMContext {
			continue
		}
		writeSeen[wr.addr] = true
		outAddrs = append(outAddrs, wr.addr)
	}

	// On 32-bit x86 (and some x64 LUT handlers), the LUT handler may read 1 or 2 VSP operands
	// where ONE operand was a symbolic value and ANOTHER operand (e.g. a pushed constant or
	// sub-register/untracked slot at [vsp0+0]/[vsp0+wsz]/[vsp0+2*wsz]) wasn't in SymMem OR
	// was read via partial-byte/nibble reads (`mov al, [vsp0+i]`)!
	// Check if any read in [vsp0 .. vsp0+3*wsz] was done with sz < wsz (e.g. nibble/byte loop
	// reading 1 byte at a time from [vsp0+0..vsp0+3]!) and promote its aligned word slot into inputs!
	if len(inputs) < 4 {
		for _, rd := range s.handlerReads {
			if rd.addr < vsp0 || rd.addr >= vsp0+uint64(wsz)*4 {
				continue
			}
			// Align down to word boundary relative to vsp0.
			rel := rd.addr - vsp0
			alignedAddr := vsp0 + (rel/uint64(wsz))*uint64(wsz)
			if readSeen[alignedAddr] {
				continue
			}
			sym, ok := s.getPreHandlerSym(alignedAddr, wsz)
			if !ok {
				continue
			}
			if _, isC := s.Arena.IsConst(sym); isC {
				continue
			}
			readSeen[alignedAddr] = true
			inputs = append(inputs, slotInfo{addr: alignedAddr, sz: wsz, sym: sym})
			if len(inputs) == 4 {
				break
			}
		}
		// Recompute inOffs/inSyms if we added byte-read-discovered inputs!
		if len(inputs) > len(inOffs) {
			opSz = wsz
			opWidth = wsz * 8
			inOffs = make([]int64, len(inputs))
			inSyms = make([]ExprID, len(inputs))
			for i, inp := range inputs {
				inOffs[i] = int64(inp.addr) - int64(vsp0)
				sym := inp.sym
				if inp.sz < opSz {
					if fullSym, ok := s.getPreHandlerSym(inp.addr, opSz); ok {
						sym = fullSym
					} else {
						sym = s.Arena.Un(EZExt, opWidth, sym)
					}
				}
				inSyms[i] = sym
			}
		}
	}

	// Check whether ALL inputs to this LUT handler are 2-value ESelects over the EXACT SAME
	// condition `cond` (e.g., VMP 3.12's branchless conditional `vJmp` flag/mask LUTs like H#52
	// where `[vsp0]` and `[vsp0+8]` are BOTH `cond ? constT : constF`!).
	// If so, we can evaluate the handler concretely at the 2 points `(in_when_true)` and
	// `(in_when_false)` in just **2 concrete calls (~20µs)** — 100% EXACT for ANY arbitrary
	// non-linear LUT (even `bsf`/`clz`/`bit-scan`/branchless offset LUTs)!
	if cond, trueVals, falseVals, ok := s.extractCommonSelectInputs(inSyms, opWidth); ok {
		for _, outAddr := range outAddrs {
			outT, outF, ok := EvalLUTHandlerTwoPoint(
				s.Img,
				s.Cache,
				s.handlerStartPC,
				endPC,
				s.handlerStartRegs,
				s.handlerStartFl,
				s.StackBase,
				s.handlerSnapStack,
				s.handlerSnapExtra,
				vsp0,
				inOffs,
				trueVals,
				falseVals,
				outAddr,
				opWidth,
			)
			if !ok {
				continue
			}
			if outT == outF {
				if curEnt, hasCur := s.SymMem[outAddr]; hasCur {
					if _, isC := s.Arena.IsConst(curEnt.sym); !isC {
						continue
					}
				}
			}
			expr := s.Arena.Select(opWidth, cond, s.Arena.Const(opWidth, outT), s.Arena.Const(opWidth, outF))
			for off := int64(-7); off < int64(opSz); off++ {
				if off < 0 && outAddr < uint64(-off) {
					continue
				}
				a := uint64(int64(outAddr) + off)
				if ent, exists := s.SymMem[a]; exists {
					if a+uint64(ent.sz) > outAddr && a < outAddr+uint64(opSz) {
						delete(s.SymMem, a)
					}
				}
			}
			s.SymMem[outAddr] = symMemEntry{sz: opSz, sym: expr}
			s.LUTSynthCount++
		}
		return
	}

	for _, outAddr := range outAddrs {
		formula, ok := SynthesizeLUTHandler(
			s.Img,
			s.Cache,
			s.handlerStartPC,
			endPC,
			s.handlerTableVA,
			s.handlerStartRegs,
			s.handlerStartFl,
			s.StackBase,
			s.handlerSnapStack,
			s.handlerSnapExtra,
			vsp0,
			inOffs,
			outAddr,
			opWidth,
		)
		if !ok {
			continue
		}
		// Check whether outAddr actually depends on ANY varied input.
		// For SynthMobius, at least one non-constant coeff (mask > 0) must be non-zero;
		// for SynthBitMask, Val0 != Val1 already guarantees real input dependence!
		dependsOnInput := formula.Kind == SynthBitMask
		if !dependsOnInput {
			for mask := 1; mask < len(formula.Coeffs); mask++ {
				if formula.Coeffs[mask] != 0 {
					dependsOnInput = true
					break
				}
			}
		}
		if !dependsOnInput {
			if curEnt, hasCur := s.SymMem[outAddr]; hasCur {
				if _, isC := s.Arena.IsConst(curEnt.sym); !isC {
					continue
				}
			}
		}
		expr := BuildSynthExpr(s.Arena, formula, inSyms)
		// Invalidate overlapping sub-entries in SymMem before writing the synthesized output,
		// matching writeMem() so sub-slice lookups never return stale pre-LUT fragments!
		for off := int64(-7); off < int64(opSz); off++ {
			if off < 0 && outAddr < uint64(-off) {
				continue
			}
			a := uint64(int64(outAddr) + off)
			if ent, exists := s.SymMem[a]; exists {
				if a+uint64(ent.sz) > outAddr && a < outAddr+uint64(opSz) {
					delete(s.SymMem, a)
				}
			}
		}
		s.SymMem[outAddr] = symMemEntry{sz: opSz, sym: expr}
		s.LUTSynthCount++
	}
}

// extractCommonSelectInputs checks if every input in inSyms is either a constant or an
// ESelect(cond, constT, constF) sharing a single common condition `cond` (with at least one
// non-constant ESelect). Returns (cond, trueVals, falseVals, true) so any arbitrary LUT
// handler on those inputs can be collapsed exactly via 2 concrete evaluations!
func (s *ExecState) extractCommonSelectInputs(inSyms []ExprID, w uint8) (ExprID, []uint64, []uint64, bool) {
	if len(inSyms) == 0 {
		return ExprInvalid, nil, nil, false
	}
	m := MaskFor(w)
	cond := ExprInvalid
	trueVals := make([]uint64, len(inSyms))
	falseVals := make([]uint64, len(inSyms))
	for i, id := range inSyms {
		if cv, ok := s.Arena.IsConst(id); ok {
			trueVals[i] = cv & m
			falseVals[i] = cv & m
			continue
		}
		e := s.Arena.Get(id)
		if e.Op != ESelect {
			return ExprInvalid, nil, nil, false
		}
		tv, tok := s.Arena.IsConst(e.B)
		fv, fok := s.Arena.IsConst(e.C)
		if !tok || !fok {
			return ExprInvalid, nil, nil, false
		}
		if cond == ExprInvalid {
			cond = e.A
			trueVals[i] = tv & m
			falseVals[i] = fv & m
		} else if e.A == cond {
			trueVals[i] = tv & m
			falseVals[i] = fv & m
		} else {
			// Also handle negated ECmp conditions cleanly!
			ce1 := s.Arena.Get(cond)
			ce2 := s.Arena.Get(e.A)
			if ce1.Op == ECmp && ce2.Op == ECmp && ce1.A == ce2.A && ce1.B == ce2.B && ce2.Aux == InvertCC(ce1.Aux) {
				trueVals[i] = fv & m
				falseVals[i] = tv & m
			} else {
				return ExprInvalid, nil, nil, false
			}
		}
	}
	if cond == ExprInvalid {
		return ExprInvalid, nil, nil, false
	}
	return cond, trueVals, falseVals, true
}

func (s *ExecState) readSnapConc(addr uint64, sz uint8) uint64 {
	addr = s.maskAddr(addr)
	if addr >= s.StackBase && addr+uint64(sz) <= s.StackBase+uint64(len(s.handlerSnapStack)) {
		off := addr - s.StackBase
		switch sz {
		case 1:
			return uint64(s.handlerSnapStack[off])
		case 2:
			return uint64(binary.LittleEndian.Uint16(s.handlerSnapStack[off:]))
		case 4:
			return uint64(binary.LittleEndian.Uint32(s.handlerSnapStack[off:]))
		case 8:
			return binary.LittleEndian.Uint64(s.handlerSnapStack[off:])
		}
	}
	var v uint64
	for i := uint8(0); i < sz; i++ {
		if b, ok := s.handlerSnapExtra[addr+uint64(i)]; ok {
			v |= uint64(b) << (8 * i)
		} else if b, ok := s.Img.ReadU8(addr + uint64(i)); ok {
			v |= uint64(b) << (8 * i)
		}
	}
	return v
}

// getPreHandlerSym retrieves the symbolic ExprID at addr as it stood at handler entry
// (before the LUT handler overwrote its VSP stack slots).
func (s *ExecState) getPreHandlerSym(addr uint64, sz uint8) (ExprID, bool) {
	addr = s.maskAddr(addr)
	bitsW := sz * 8
	if s.handlerSnapSym != nil {
		if ent, ok := s.handlerSnapSym[addr]; ok && ent.sz == sz {
			return ent.sym, true
		}
		for off := uint64(0); off < 8; off++ {
			if addr < off {
				break
			}
			base := addr - off
			if ent, ok := s.handlerSnapSym[base]; ok && off+uint64(sz) <= uint64(ent.sz) {
				if off == 0 {
					return s.Arena.Un(ETrunc, bitsW, ent.sym), true
				}
				srcW := s.Arena.Get(ent.sym).Width
				shifted := s.Arena.Bin(EShr, srcW, ent.sym, s.Arena.Const(srcW, off*8))
				return s.Arena.Un(ETrunc, bitsW, shifted), true
			}
		}
		// Try reassembling from two half-sized pre-handler slots (e.g. 2x32-bit -> 64-bit).
		if sz > 1 {
			half := sz / 2
			lo, okLo := s.handlerSnapSym[addr]
			hi, okHi := s.handlerSnapSym[addr+uint64(half)]
			if okLo && okHi && lo.sz == half && hi.sz == half {
				loZ := s.Arena.Un(EZExt, bitsW, lo.sym)
				hiZ := s.Arena.Bin(EShl, bitsW, s.Arena.Un(EZExt, bitsW, hi.sym), s.Arena.Const(bitsW, uint64(half)*8))
				return s.Arena.Bin(EOr, bitsW, loZ, hiZ), true
			}
		}
	}
	return ExprInvalid, false
}

// checkVMJumpSplit inspects VIP at each VM handler boundary to detect:
//   - Branchless conditional vJmp: VIP became an ESelect(cond, vipTrue, vipFalse)
//     (or symbolic expression selecting between two distinct PE bytecode VAs)
//   - Unconditional loop back-edge / join target: only split when VIP jumps
//     non-contiguously to a previously visited block key (via StopAtKey or seenTraceVIP)!
//     Ordinary straight-line `vJmp` trampolines between bytecode chunks are followed
//     without splitting so live VSP temporaries are never lost!
func (s *ExecState) checkVMJumpSplit(tr *BlockTrace, curVIP SymVal, prevVIP, handlerPC uint64, seenTraceVIP map[uint64]bool) *BlockTrace {
	if prevVIP == 0 || curVIP.Conc == prevVIP {
		return nil
	}

	// Case A: Symbolic conditional VIP (ESelect(cond, vipT, vipF) or symbolic formula over 2 targets).
	if _, isConst := s.Arena.IsConst(curVIP.Sym); !isConst {
		if cond, vipT, vipF, ok := s.extractConditionalVIP(curVIP.Sym, curVIP.Conc); ok {
			// Infer the exact VSP-stack boundary slot -> GPR mapping at this vJmp boundary
			// BEFORE extracting OutRegs and cloning TrueState/FalseState!
			if bmap := s.inferVSPBoundarySlots(); len(bmap) > 0 {
				s.BoundarySlotToReg = bmap
			}
			trueSt := s.Snapshot()
			trueSt.Regs[s.Roles.VIPReg] = SymVal{Conc: vipT, Sym: s.Arena.Const(s.WordBits, vipT)}
			falseSt := s.Snapshot()
			falseSt.Regs[s.Roles.VIPReg] = SymVal{Conc: vipF, Sym: s.Arena.Const(s.WordBits, vipF)}

			tr.ExitKind = ExitCondBr
			tr.EndPC = s.PC
			tr.Stmts = append([]IRStmt(nil), s.Stmts...)
			tr.OutRegs = s.ExtractVMOutRegs()
			tr.Cond = cond
			tr.TrueKey = vipT
			tr.FalseKey = vipF
			tr.TrueState = trueSt
			tr.FalseState = falseSt
			tr.HandlerCount = s.HandlerCount
			tr.LUTSynthCount = s.LUTSynthCount
			return tr
		}
	}

	// Case B: Unconditional vJmp returning to an already-known block key (loop back-edge or CFG merge).
	// CRITICAL: Verify curVIP.Conc is actually a valid address INSIDE the PE image (if VIPReg
	// was transiently overwritten during vExit/epilogue with a user scalar like `0x3` or `0x43`,
	// it is NOT a bytecode VIP and must NEVER trigger a fake ExitJmp split!).
	if !s.Img.InImage(curVIP.Conc) {
		return nil
	}
	delta := int64(curVIP.Conc) - int64(prevVIP)
	if delta < -64 || delta > 64 {
		shouldSplit := seenTraceVIP[curVIP.Conc]
		if !shouldSplit && s.StopAtKey != nil {
			shouldSplit = s.StopAtKey(curVIP.Conc, handlerPC)
		}
		if shouldSplit {
			// Preserve existing BoundarySlotToReg if this jump targets a loop header that already
			// established its VSP slot layout, otherwise infer from the current VSP frame!
			if len(s.BoundarySlotToReg) == 0 {
				if bmap := s.inferVSPBoundarySlots(); len(bmap) > 0 {
					s.BoundarySlotToReg = bmap
				}
			}
			nextSt := s.Snapshot()
			tr.ExitKind = ExitJmp
			tr.EndPC = s.PC
			tr.Stmts = append([]IRStmt(nil), s.Stmts...)
			tr.OutRegs = s.ExtractVMOutRegs()
			tr.TrueKey = curVIP.Conc
			tr.TrueState = nextSt
			tr.HandlerCount = s.HandlerCount
			tr.LUTSynthCount = s.LUTSynthCount
			return tr
		}
	}

	return nil
}

// extractConditionalVIP analyzes a symbolic VIP expression to recover (cond, vipTrue, vipFalse).
func (s *ExecState) extractConditionalVIP(vipSym ExprID, vipConc uint64) (ExprID, uint64, uint64, bool) {
	e := s.Arena.Get(vipSym)
	if e.Op == ESelect {
		tVal, tok := s.Arena.IsConst(e.B)
		fVal, fok := s.Arena.IsConst(e.C)
		if tok && fok && tVal != fVal && s.Img.InImage(tVal) && s.Img.InImage(fVal) {
			return e.A, tVal, fVal, true
		}
	}
	// Pattern: base + (cond * delta) or base ^ (mask & (t^f)) where cond is an ECmp or 0/1 bit.
	// Find an embedded ECmp node and evaluate vipSym at cond=1 and cond=0!
	cmpID := s.findFirstCmp(vipSym, 0)
	if cmpID != ExprInvalid {
		v1, ok1 := s.Arena.EvalWith(vipSym, func(id ExprID, _ Expr) (uint64, bool) {
			if id == cmpID {
				return 1, true
			}
			return 0, false
		})
		v0, ok0 := s.Arena.EvalWith(vipSym, func(id ExprID, _ Expr) (uint64, bool) {
			if id == cmpID {
				return 0, true
			}
			return 0, false
		})
		if ok1 && ok0 && v1 != v0 && s.Img.InImage(v1) && s.Img.InImage(v0) {
			return cmpID, v1, v0, true
		}
	}
	// Pattern: ELoad from a VSP-indexed 2-entry branch table `[vsp_const + (cond << shift)]`!
	if e.Op == ELoad {
		addrCmp := s.findFirstCmp(e.A, 0)
		if addrCmp != ExprInvalid {
			a1, ok1 := s.Arena.EvalWith(e.A, func(id ExprID, _ Expr) (uint64, bool) {
				if id == addrCmp {
					return 1, true
				}
				return 0, false
			})
			a0, ok0 := s.Arena.EvalWith(e.A, func(id ExprID, _ Expr) (uint64, bool) {
				if id == addrCmp {
					return 0, true
				}
				return 0, false
			})
			if ok1 && ok0 && a1 != a0 {
				tVal := s.readConcMem(a1, s.WordSize)
				fVal := s.readConcMem(a0, s.WordSize)
				if tVal != fVal && s.Img.InImage(tVal) && s.Img.InImage(fVal) {
					return addrCmp, tVal, fVal, true
				}
			}
		}
	}
	_ = vipConc
	return ExprInvalid, 0, 0, false
}

func (s *ExecState) findFirstCmp(id ExprID, depth int) ExprID {
	if id == ExprInvalid || depth > 24 {
		return ExprInvalid
	}
	e := s.Arena.Get(id)
	if e.Op == ECmp {
		return id
	}
	if r := s.findFirstCmp(e.A, depth+1); r != ExprInvalid {
		return r
	}
	if r := s.findFirstCmp(e.B, depth+1); r != ExprInvalid {
		return r
	}
	if r := s.findFirstCmp(e.C, depth+1); r != ExprInvalid {
		return r
	}
	return ExprInvalid
}

// checkVExitCall detects when a VM vExit leaves VMP to invoke an external native
// function (where `[RSP]` holds a return address into a `.text` VM re-entry stub
// rather than Roles.RetSentinel).
func (s *ExecState) checkVExitCall(tr *BlockTrace, calleePC uint64) *BlockTrace {
	retSlot := s.readConcMem(s.Regs[x86.RSP].Conc, s.WordSize)
	if retSlot == s.Roles.RetSentinel || !s.Img.InImage(retSlot) {
		return nil
	}
	// Check if calleePC looks like an IAT jmp stub (`jmp [iat]`) or a regular function in `.text`.
	inst, ok := s.DecCache.DecodeAt(calleePC)
	if !ok {
		return nil
	}
	// Pop the return address pushed by VM for the native callee, then emit ExitCall!
	var indAddr ExprID
	targetVA := calleePC
	isDirect := true
	if inst.Op == x86.OpJMP && inst.NumOps == 1 && inst.Ops[0].Kind == x86.OperMem {
		ea := s.calcEA(inst.Ops[0], calleePC+uint64(inst.Len), inst.AddrSize)
		targetVA = 0
		indAddr = ea.Sym
		isDirect = false
	}
	// Pop the return address so the post-call state resumes cleanly at retSlot!
	s.popSym()
	return s.emitCallExit(tr, retSlot, targetVA, indAddr, ExprInvalid, isDirect)
}

// emitCallExit builds an ExitCall BlockTrace, emitting pre-call StmtAssign statements for
// modified native argument registers (matching codegen contract #30) and preparing a
// post-call TrueState at returnPC with caller-saved registers bound to ECallRet!
func (s *ExecState) emitCallExit(tr *BlockTrace, returnPC, targetVA uint64, indAddr, indVal ExprID, isDirect bool) *BlockTrace {
	callIdx := s.CallCount
	s.CallCount++

	// Emit StmtAssign(DstSlot=-1) for modified argument / caller-saved registers before StmtCall.
	var argRegs []uint8
	if s.Is64 {
		argRegs = []uint8{x86.RCX, x86.RDX, x86.R8, x86.R9, x86.RAX, x86.RSI, x86.RDI, x86.RBX}
	} else {
		argRegs = []uint8{x86.RAX, x86.RCX, x86.RDX}
	}
	for _, r := range argRegs {
		sym := s.Regs[r].Sym
		if sym == ExprInvalid || sym == s.Arena.RegIn(s.WordBits, r) {
			continue
		}
		s.Stmts = append(s.Stmts, IRStmt{
			Kind:    StmtAssign,
			DstReg:  r,
			DstSlot: -1,
			Val:     sym,
			Width:   s.WordBits,
		})
	}

	callStmt := IRStmt{
		Kind:  StmtCall,
		Width: s.WordBits,
	}
	if isDirect && targetVA != 0 {
		callStmt.TargetVA = targetVA
	} else if indAddr != ExprInvalid {
		callStmt.Addr = indAddr
	} else {
		callStmt.Val = indVal
	}
	s.Stmts = append(s.Stmts, callStmt)

	// Prepare post-call continuation state at returnPC.
	post := s.Snapshot()
	post.PC = returnPC
	post.InVM = false
	post.CallCount = s.CallCount
	var clobbered []uint8
	if s.Is64 {
		clobbered = []uint8{x86.RAX, x86.RCX, x86.RDX, x86.R8, x86.R9, x86.R10, x86.R11}
	} else {
		clobbered = []uint8{x86.RAX, x86.RCX, x86.RDX}
	}
	for _, r := range clobbered {
		post.Regs[r] = SymVal{
			Conc: 0x200 + uint64(callIdx)*16 + uint64(r),
			Sym:  s.Arena.CallRet(s.WordBits, callIdx, r),
		}
	}

	tr.ExitKind = ExitCall
	tr.EndPC = s.PC
	tr.Stmts = append([]IRStmt(nil), s.Stmts...)
	tr.OutRegs = s.ExtractVMOutRegs()
	tr.TrueKey = returnPC
	tr.TrueState = post
	tr.CallInfo = CallSiteInfo{
		TargetVA:     callStmt.TargetVA,
		IndirectAddr: callStmt.Addr,
		IndirectVal:  callStmt.Val,
		ReturnPC:     returnPC,
		ReturnIsVM:   s.isVMPVA(returnPC),
		CallIdx:      callIdx,
	}
	tr.HandlerCount = s.HandlerCount
	tr.LUTSynthCount = s.LUTSynthCount
	return tr
}

// stepDual executes a single decoded x86/x64 instruction simultaneously on both
// concrete and symbolic lanes.
func (s *ExecState) stepDual(inst x86.Inst, pc, nextPC uint64) error {
	wb := s.WordBits
	opSz := inst.OpSize
	if opSz == 0 {
		opSz = s.WordSize
	}
	bitsW := opSz * 8
	addrSz := inst.AddrSize
	if addrSz == 0 {
		addrSz = s.WordSize
	}

	switch inst.Op {
	case x86.OpNOP, x86.OpPAUSE, x86.OpFENCE, x86.OpPREFETCH, x86.OpWAIT, x86.OpX87NOP:
		s.PC = nextPC

	case x86.OpMOV:
		src := s.readOp(inst.Ops[1], nextPC, addrSz)
		s.writeOp(inst.Ops[0], nextPC, addrSz, src)
		s.PC = nextPC

	case x86.OpMOVZX:
		src := s.readOp(inst.Ops[1], nextPC, addrSz)
		dstBits := inst.Ops[0].Size * 8
		if dstBits == 0 {
			dstBits = bitsW
		}
		res := SymVal{
			Conc: src.Conc & MaskFor(inst.Ops[1].Size*8),
			Sym:  s.Arena.Un(EZExt, dstBits, src.Sym),
		}
		s.writeOp(inst.Ops[0], nextPC, addrSz, res)
		s.PC = nextPC

	case x86.OpMOVSX, x86.OpMOVSXD:
		src := s.readOp(inst.Ops[1], nextPC, addrSz)
		srcBits := inst.Ops[1].Size * 8
		dstBits := inst.Ops[0].Size * 8
		if dstBits == 0 {
			dstBits = bitsW
		}
		res := SymVal{
			Conc: SignExtend(src.Conc, srcBits, dstBits),
			Sym:  s.Arena.Un(ESExt, dstBits, src.Sym),
		}
		s.writeOp(inst.Ops[0], nextPC, addrSz, res)
		s.PC = nextPC

	case x86.OpLEA:
		ea := s.calcEA(inst.Ops[1], nextPC, addrSz)
		dstSz := inst.Ops[0].Size
		if dstSz == 0 {
			dstSz = opSz
		}
		dstBits := dstSz * 8
		res := SymVal{
			Conc: ea.Conc & MaskFor(dstBits),
			Sym:  s.Arena.Un(ETrunc, dstBits, ea.Sym),
		}
		s.writeOp(inst.Ops[0], nextPC, addrSz, res)
		s.PC = nextPC

	case x86.OpXCHG:
		a := s.readOp(inst.Ops[0], nextPC, addrSz)
		b := s.readOp(inst.Ops[1], nextPC, addrSz)
		s.writeOp(inst.Ops[0], nextPC, addrSz, b)
		s.writeOp(inst.Ops[1], nextPC, addrSz, a)
		s.PC = nextPC

	case x86.OpXADD:
		a := s.readOp(inst.Ops[0], nextPC, addrSz)
		b := s.readOp(inst.Ops[1], nextPC, addrSz)
		w := inst.Ops[0].Size * 8
		sumSym := s.Arena.Bin(EAdd, w, a.Sym, b.Sym)
		sumConc := s.setFlagsAdd(a.Conc, b.Conc, 0, w, a.Sym, b.Sym, sumSym)
		s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: sumConc, Sym: sumSym})
		s.writeOp(inst.Ops[1], nextPC, addrSz, a)
		s.PC = nextPC

	case x86.OpCMPXCHG:
		sz := inst.Ops[0].Size
		w := sz * 8
		acc := s.readReg(x86.RAX, sz)
		dst := s.readOp(inst.Ops[0], nextPC, addrSz)
		src := s.readOp(inst.Ops[1], nextPC, addrSz)
		diffSym := s.Arena.Bin(ESub, w, acc.Sym, dst.Sym)
		s.setFlagsSub(acc.Conc, dst.Conc, 0, w, acc.Sym, dst.Sym, diffSym)
		if (acc.Conc & MaskFor(w)) == (dst.Conc & MaskFor(w)) {
			s.writeOp(inst.Ops[0], nextPC, addrSz, src)
		} else {
			s.writeReg(x86.RAX, sz, dst)
		}
		s.PC = nextPC

	case x86.OpPUSH:
		var v SymVal
		if inst.Ops[0].Kind == x86.OperImm {
			iv := SignExtend(inst.Ops[0].Imm, inst.Ops[0].Size*8, wb)
			v = SymVal{Conc: iv, Sym: s.Arena.Const(wb, iv)}
		} else {
			v = s.readOp(inst.Ops[0], nextPC, addrSz)
			if inst.Ops[0].Size < s.WordSize {
				v.Sym = s.Arena.Un(EZExt, wb, v.Sym)
			}
		}
		s.pushSym(v)
		s.PC = nextPC

	case x86.OpPOP:
		v := s.popSym()
		s.writeOp(inst.Ops[0], nextPC, addrSz, v)
		s.PC = nextPC

	case x86.OpPUSHF:
		// Build a symbolic RFLAGS bitmask when SymF holds a live comparison/logic result so
		// VMP 3.12's branchless conditional vJmp (`pushfq; ...; shr/and flag; [VSP + offset]`)
		// retains the exact symbolic `ECmp` condition!
		flConc := s.Flags & MaskFor(wb)
		flSym := s.buildSymFlags(wb, flConc)
		s.pushSym(SymVal{Conc: flConc, Sym: flSym})
		s.PC = nextPC

	case x86.OpPOPF:
		v := s.popSym()
		s.Flags = (v.Conc & 0x00000DD5) | 0x202
		s.SymF = symFlagState{}
		s.PC = nextPC

	case x86.OpPUSHAD:
		origSP := s.Regs[x86.RSP]
		for _, r := range []uint8{x86.RAX, x86.RCX, x86.RDX, x86.RBX} {
			s.pushSym(s.Regs[r])
		}
		s.pushSym(origSP)
		for _, r := range []uint8{x86.RBP, x86.RSI, x86.RDI} {
			s.pushSym(s.Regs[r])
		}
		s.PC = nextPC

	case x86.OpPOPAD:
		s.Regs[x86.RDI] = s.popSym()
		s.Regs[x86.RSI] = s.popSym()
		s.Regs[x86.RBP] = s.popSym()
		_ = s.popSym() // skip ESP
		s.Regs[x86.RBX] = s.popSym()
		s.Regs[x86.RDX] = s.popSym()
		s.Regs[x86.RCX] = s.popSym()
		s.Regs[x86.RAX] = s.popSym()
		s.PC = nextPC

	case x86.OpLEAVE:
		s.Regs[x86.RSP] = s.Regs[x86.RBP]
		s.Regs[x86.RBP] = s.popSym()
		s.PC = nextPC

	case x86.OpADD, x86.OpADC:
		sz := inst.Ops[0].Size
		w := sz * 8
		a := s.readOp(inst.Ops[0], nextPC, addrSz)
		b := s.readOp(inst.Ops[1], nextPC, addrSz)
		if inst.Ops[1].Kind == x86.OperImm && inst.Ops[1].Size < sz {
			b.Conc = SignExtend(b.Conc, inst.Ops[1].Size*8, w)
			b.Sym = s.Arena.Const(w, b.Conc)
		}
		var cin uint64
		var cinSym ExprID
		if inst.Op == x86.OpADC {
			if (s.Flags & x86.FlagCF) != 0 {
				cin = 1
			}
			if s.SymF.valid && s.SymF.cfSym != ExprInvalid {
				cinSym = s.Arena.Un(EZExt, w, s.SymF.cfSym)
			} else {
				cinSym = s.Arena.Const(w, cin)
			}
		}
		sumSym := s.Arena.Bin(EAdd, w, a.Sym, b.Sym)
		if inst.Op == x86.OpADC {
			sumSym = s.Arena.Bin(EAdd, w, sumSym, cinSym)
		}
		resConc := s.setFlagsAdd(a.Conc, b.Conc, cin, w, a.Sym, b.Sym, sumSym)
		s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: resConc, Sym: sumSym})
		s.PC = nextPC

	case x86.OpSUB, x86.OpSBB, x86.OpCMP:
		sz := inst.Ops[0].Size
		w := sz * 8
		a := s.readOp(inst.Ops[0], nextPC, addrSz)
		b := s.readOp(inst.Ops[1], nextPC, addrSz)
		if inst.Ops[1].Kind == x86.OperImm && inst.Ops[1].Size < sz {
			b.Conc = SignExtend(b.Conc, inst.Ops[1].Size*8, w)
			b.Sym = s.Arena.Const(w, b.Conc)
		}
		var bin uint64
		var binSym ExprID
		if inst.Op == x86.OpSBB {
			if (s.Flags & x86.FlagCF) != 0 {
				bin = 1
			}
			if s.SymF.valid && s.SymF.cfSym != ExprInvalid {
				binSym = s.Arena.Un(EZExt, w, s.SymF.cfSym)
			} else {
				binSym = s.Arena.Const(w, bin)
			}
		}
		diffSym := s.Arena.Bin(ESub, w, a.Sym, b.Sym)
		if inst.Op == x86.OpSBB {
			diffSym = s.Arena.Bin(ESub, w, diffSym, binSym)
		}
		resConc := s.setFlagsSub(a.Conc, b.Conc, bin, w, a.Sym, b.Sym, diffSym)
		if inst.Op != x86.OpCMP {
			s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: resConc, Sym: diffSym})
		}
		s.PC = nextPC

	case x86.OpAND, x86.OpOR, x86.OpXOR, x86.OpTEST:
		sz := inst.Ops[0].Size
		w := sz * 8
		a := s.readOp(inst.Ops[0], nextPC, addrSz)
		b := s.readOp(inst.Ops[1], nextPC, addrSz)
		if inst.Ops[1].Kind == x86.OperImm && inst.Ops[1].Size < sz {
			b.Conc = SignExtend(b.Conc, inst.Ops[1].Size*8, w)
			b.Sym = s.Arena.Const(w, b.Conc)
		}
		var resConc uint64
		var resSym ExprID
		switch inst.Op {
		case x86.OpAND, x86.OpTEST:
			resConc = (a.Conc & b.Conc) & MaskFor(w)
			resSym = s.Arena.Bin(EAnd, w, a.Sym, b.Sym)
		case x86.OpOR:
			resConc = (a.Conc | b.Conc) & MaskFor(w)
			resSym = s.Arena.Bin(EOr, w, a.Sym, b.Sym)
		case x86.OpXOR:
			resConc = (a.Conc ^ b.Conc) & MaskFor(w)
			resSym = s.Arena.Bin(EXor, w, a.Sym, b.Sym)
		}
		s.setFlagsLogic(resConc, w, resSym)
		if inst.Op != x86.OpTEST {
			s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: resConc, Sym: resSym})
		}
		s.PC = nextPC

	case x86.OpNOT:
		sz := inst.Ops[0].Size
		w := sz * 8
		a := s.readOp(inst.Ops[0], nextPC, addrSz)
		res := SymVal{Conc: (^a.Conc) & MaskFor(w), Sym: s.Arena.Un(ENot, w, a.Sym)}
		s.writeOp(inst.Ops[0], nextPC, addrSz, res)
		s.PC = nextPC

	case x86.OpNEG:
		sz := inst.Ops[0].Size
		w := sz * 8
		a := s.readOp(inst.Ops[0], nextPC, addrSz)
		negSym := s.Arena.Un(ENeg, w, a.Sym)
		resConc := s.setFlagsSub(0, a.Conc, 0, w, s.Arena.Const(w, 0), a.Sym, negSym)
		s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: resConc, Sym: negSym})
		s.PC = nextPC

	case x86.OpINC, x86.OpDEC:
		sz := inst.Ops[0].Size
		w := sz * 8
		a := s.readOp(inst.Ops[0], nextPC, addrSz)
		var resConc uint64
		var resSym ExprID
		if inst.Op == x86.OpINC {
			resConc = (a.Conc + 1) & MaskFor(w)
			resSym = s.Arena.Bin(EAdd, w, a.Sym, s.Arena.Const(w, 1))
			s.setFlagsIncDec(a.Conc, resConc, true, w, resSym)
		} else {
			resConc = (a.Conc - 1) & MaskFor(w)
			resSym = s.Arena.Bin(ESub, w, a.Sym, s.Arena.Const(w, 1))
			s.setFlagsIncDec(a.Conc, resConc, false, w, resSym)
		}
		s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: resConc, Sym: resSym})
		s.PC = nextPC

	case x86.OpSHL, x86.OpSHR, x86.OpSAR, x86.OpROL, x86.OpROR, x86.OpRCL, x86.OpRCR:
		s.stepShiftRotate(inst, nextPC, addrSz)
		s.PC = nextPC

	case x86.OpSHLD, x86.OpSHRD:
		s.stepDoubleShift(inst, nextPC, addrSz)
		s.PC = nextPC

	case x86.OpIMUL:
		s.stepIMUL(inst, nextPC, addrSz)
		s.PC = nextPC

	case x86.OpMUL:
		s.stepMUL(inst, nextPC, addrSz)
		s.PC = nextPC

	case x86.OpDIV, x86.OpIDIV:
		if err := s.stepDIV(inst, nextPC, addrSz); err != nil {
			return err
		}
		s.PC = nextPC

	case x86.OpCBW:
		al := s.readReg(x86.RAX, 1)
		s.writeReg(x86.RAX, 2, SymVal{Conc: SignExtend(al.Conc, 8, 16), Sym: s.Arena.Un(ESExt, 16, al.Sym)})
		s.PC = nextPC
	case x86.OpCWDE:
		ax := s.readReg(x86.RAX, 2)
		s.writeReg(x86.RAX, 4, SymVal{Conc: SignExtend(ax.Conc, 16, 32), Sym: s.Arena.Un(ESExt, 32, ax.Sym)})
		s.PC = nextPC
	case x86.OpCDQE:
		eax := s.readReg(x86.RAX, 4)
		s.writeReg(x86.RAX, 8, SymVal{Conc: SignExtend(eax.Conc, 32, 64), Sym: s.Arena.Un(ESExt, 64, eax.Sym)})
		s.PC = nextPC
	case x86.OpCWD:
		ax := s.readReg(x86.RAX, 2)
		sign := uint64(0)
		if (ax.Conc & 0x8000) != 0 {
			sign = 0xFFFF
		}
		s.writeReg(x86.RDX, 2, SymVal{Conc: sign, Sym: s.Arena.Bin(ESar, 16, ax.Sym, s.Arena.Const(16, 15))})
		s.PC = nextPC
	case x86.OpCDQ:
		eax := s.readReg(x86.RAX, 4)
		sign := uint64(0)
		if (eax.Conc & 0x80000000) != 0 {
			sign = 0xFFFFFFFF
		}
		s.writeReg(x86.RDX, 4, SymVal{Conc: sign, Sym: s.Arena.Bin(ESar, 32, eax.Sym, s.Arena.Const(32, 31))})
		s.PC = nextPC
	case x86.OpCQO:
		rax := s.readReg(x86.RAX, 8)
		sign := uint64(0)
		if (rax.Conc & (1 << 63)) != 0 {
			sign = ^uint64(0)
		}
		s.writeReg(x86.RDX, 8, SymVal{Conc: sign, Sym: s.Arena.Bin(ESar, 64, rax.Sym, s.Arena.Const(64, 63))})
		s.PC = nextPC

	case x86.OpBT, x86.OpBTS, x86.OpBTR, x86.OpBTC:
		sz := inst.Ops[0].Size
		w := sz * 8
		dst := s.readOp(inst.Ops[0], nextPC, addrSz)
		idx := s.readOp(inst.Ops[1], nextPC, addrSz)
		bit := uint(idx.Conc & uint64(w-1))
		mask := uint64(1) << bit
		oldBit := (dst.Conc >> bit) & 1
		if oldBit != 0 {
			s.Flags |= x86.FlagCF
		} else {
			s.Flags &^= x86.FlagCF
		}
		// Track symbolic CF for BT/BTS/BTR/BTC.
		bitMaskSym := s.Arena.Bin(EShl, w, s.Arena.Const(w, 1), s.Arena.Bin(EAnd, w, s.Arena.Un(EZExt, w, idx.Sym), s.Arena.Const(w, uint64(w-1))))
		tested := s.Arena.Bin(EAnd, w, dst.Sym, bitMaskSym)
		s.SymF.valid = true
		s.SymF.cfSym = s.Arena.Cmp(x86.CC_NE, 8, tested, s.Arena.Const(w, 0))
		switch inst.Op {
		case x86.OpBTS:
			s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: (dst.Conc | mask) & MaskFor(w), Sym: s.Arena.Bin(EOr, w, dst.Sym, bitMaskSym)})
		case x86.OpBTR:
			s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: (dst.Conc &^ mask) & MaskFor(w), Sym: s.Arena.Bin(EAnd, w, dst.Sym, s.Arena.Un(ENot, w, bitMaskSym))})
		case x86.OpBTC:
			s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: (dst.Conc ^ mask) & MaskFor(w), Sym: s.Arena.Bin(EXor, w, dst.Sym, bitMaskSym)})
		}
		s.PC = nextPC

	case x86.OpBSWAP:
		sz := inst.Ops[0].Size
		w := sz * 8
		a := s.readOp(inst.Ops[0], nextPC, addrSz)
		var resConc uint64
		if w == 64 {
			resConc = bits.ReverseBytes64(a.Conc)
		} else {
			resConc = uint64(bits.ReverseBytes32(uint32(a.Conc)))
		}
		var resSym ExprID
		if _, isC := s.Arena.IsConst(a.Sym); isC {
			resSym = s.Arena.Const(w, resConc)
		} else {
			resSym = s.buildBswapExpr(a.Sym, w)
		}
		s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: resConc, Sym: resSym})
		s.PC = nextPC

	case x86.OpBSF, x86.OpBSR, x86.OpTZCNT, x86.OpLZCNT, x86.OpPOPCNT:
		sz := inst.Ops[0].Size
		w := sz * 8
		src := s.readOp(inst.Ops[1], nextPC, addrSz)
		v := src.Conc & MaskFor(w)
		var res uint64
		switch inst.Op {
		case x86.OpBSF:
			if v == 0 {
				s.Flags |= x86.FlagZF
				res = s.readOp(inst.Ops[0], nextPC, addrSz).Conc
			} else {
				s.Flags &^= x86.FlagZF
				res = uint64(bits.TrailingZeros64(v))
			}
		case x86.OpBSR:
			if v == 0 {
				s.Flags |= x86.FlagZF
				res = s.readOp(inst.Ops[0], nextPC, addrSz).Conc
			} else {
				s.Flags &^= x86.FlagZF
				res = uint64(63 - bits.LeadingZeros64(v))
			}
		case x86.OpTZCNT:
			if v == 0 {
				res = uint64(w)
				s.Flags |= x86.FlagCF
			} else {
				res = uint64(bits.TrailingZeros64(v))
				s.Flags &^= x86.FlagCF
			}
		case x86.OpLZCNT:
			if v == 0 {
				res = uint64(w)
				s.Flags |= x86.FlagCF
			} else {
				res = uint64(bits.LeadingZeros64(v) - (64 - int(w)))
				s.Flags &^= x86.FlagCF
			}
		case x86.OpPOPCNT:
			res = uint64(bits.OnesCount64(v))
			if res == 0 {
				s.Flags |= x86.FlagZF
			} else {
				s.Flags &^= x86.FlagZF
			}
		}
		s.SymF = symFlagState{}
		s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: res & MaskFor(w), Sym: s.Arena.Const(w, res)})
		s.PC = nextPC

	case x86.OpCMOVCC:
		sz := inst.Ops[0].Size
		w := sz * 8
		dst := s.readOp(inst.Ops[0], nextPC, addrSz)
		src := s.readOp(inst.Ops[1], nextPC, addrSz)
		condSym := s.evalCCSym(inst.CC)
		taken := s.evalCCConc(inst.CC)
		resConc := dst.Conc
		if taken {
			resConc = src.Conc
		}
		resSym := s.Arena.Select(w, condSym, src.Sym, dst.Sym)
		// In x64 mode, even a non-taken 32-bit CMOVcc zero-extends the 32-bit dest register!
		s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: resConc, Sym: resSym})
		s.PC = nextPC

	case x86.OpSETCC:
		condSym := s.evalCCSym(inst.CC)
		var c uint64
		if s.evalCCConc(inst.CC) {
			c = 1
		}
		s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: c, Sym: condSym})
		s.PC = nextPC

	case x86.OpCLC:
		s.Flags &^= x86.FlagCF
		s.SymF.cfSym = s.Arena.Const(8, 0)
		s.PC = nextPC
	case x86.OpSTC:
		s.Flags |= x86.FlagCF
		s.SymF.cfSym = s.Arena.Const(8, 1)
		s.PC = nextPC
	case x86.OpCMC:
		s.Flags ^= x86.FlagCF
		if s.SymF.cfSym != ExprInvalid {
			s.SymF.cfSym = s.Arena.Bin(EXor, 8, s.SymF.cfSym, s.Arena.Const(8, 1))
		}
		s.PC = nextPC
	case x86.OpCLD:
		s.Flags &^= x86.FlagDF
		s.PC = nextPC
	case x86.OpSTD:
		s.Flags |= x86.FlagDF
		s.PC = nextPC
	case x86.OpLAHF:
		ah := (s.Flags & 0xD5) | 0x02
		s.writeReg(x86.AH, 1, SymVal{Conc: ah, Sym: s.Arena.Const(8, ah)})
		s.PC = nextPC
	case x86.OpSAHF:
		ah := s.readReg(x86.AH, 1).Conc
		s.Flags = (s.Flags &^ 0xD5) | (ah & 0xD5) | 0x02
		s.SymF = symFlagState{}
		s.PC = nextPC

	case x86.OpLOOP, x86.OpLOOPE, x86.OpLOOPNE:
		cnt := s.readReg(x86.RCX, addrSz)
		nc := (cnt.Conc - 1) & MaskFor(addrSz*8)
		ns := s.Arena.Bin(ESub, addrSz*8, cnt.Sym, s.Arena.Const(addrSz*8, 1))
		s.writeReg(x86.RCX, addrSz, SymVal{Conc: nc, Sym: ns})
		take := nc != 0
		if inst.Op == x86.OpLOOPE {
			take = take && (s.Flags&x86.FlagZF) != 0
		} else if inst.Op == x86.OpLOOPNE {
			take = take && (s.Flags&x86.FlagZF) == 0
		}
		if take {
			s.PC = uint64(int64(nextPC) + inst.Ops[0].Disp)
		} else {
			s.PC = nextPC
		}

	case x86.OpJRCXZ:
		cnt := s.readReg(x86.RCX, addrSz)
		if cnt.Conc == 0 {
			s.PC = uint64(int64(nextPC) + inst.Ops[0].Disp)
		} else {
			s.PC = nextPC
		}

	case x86.OpMOVS, x86.OpSTOS, x86.OpLODS, x86.OpSCAS, x86.OpCMPS:
		s.stepStringOp(inst, addrSz)
		s.PC = nextPC

	case x86.OpCPUID:
		s.writeReg(x86.RAX, 4, SymVal{Conc: 1, Sym: s.Arena.Const(32, 1)})
		s.writeReg(x86.RBX, 4, SymVal{Conc: 0, Sym: s.Arena.Const(32, 0)})
		s.writeReg(x86.RCX, 4, SymVal{Conc: 0, Sym: s.Arena.Const(32, 0)})
		s.writeReg(x86.RDX, 4, SymVal{Conc: 0x078BFBFF, Sym: s.Arena.Const(32, 0x078BFBFF)})
		s.PC = nextPC

	case x86.OpRDTSC, x86.OpRDTSCP:
		s.writeReg(x86.RAX, 4, SymVal{Conc: 0x100000, Sym: s.Arena.Const(32, 0x100000)})
		s.writeReg(x86.RDX, 4, SymVal{Conc: 0, Sym: s.Arena.Const(32, 0)})
		if inst.Op == x86.OpRDTSCP {
			s.writeReg(x86.RCX, 4, SymVal{Conc: 0, Sym: s.Arena.Const(32, 0)})
		}
		s.PC = nextPC

	case x86.OpMOVSEG:
		if inst.Ops[0].Kind == x86.OperReg && inst.Ops[1].Kind == x86.OperReg {
			s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: 0x2B, Sym: s.Arena.Const(inst.Ops[0].Size*8, 0x2B)})
		}
		s.PC = nextPC

	case x86.OpPUSHSEG:
		s.pushSym(SymVal{Conc: 0x2B, Sym: s.Arena.Const(wb, 0x2B)})
		s.PC = nextPC

	case x86.OpPOPSEG:
		_ = s.popSym()
		s.PC = nextPC

	case x86.OpMOVDQU, x86.OpMOVDQA, x86.OpMOVUPS, x86.OpMOVAPS, x86.OpMOVQ, x86.OpMOVD,
		x86.OpMOVSD, x86.OpMOVSS, x86.OpPCMPEQB, x86.OpPCMPEQD, x86.OpPMOVMSKB,
		x86.OpPSHUFD, x86.OpPUNPCKLBW, x86.OpPUNPCKLWD, x86.OpPSRLQ, x86.OpPSRLDQ, x86.OpPSLLQ, x86.OpPSLLDQ,
		x86.OpPXOR, x86.OpPOR, x86.OpPAND, x86.OpPANDN, x86.OpLDMXCSR, x86.OpSTMXCSR,
		x86.OpFXSAVE, x86.OpFXRSTOR:
		// Basic SSE/x87 concrete preservation for VMP junk/save-restore & C++ scalar/SIMD ops.
		s.stepBasicSSE(inst, nextPC, addrSz)
		s.PC = nextPC

	case x86.OpENTER:
		s.pushSym(s.Regs[x86.RBP])
		s.Regs[x86.RBP] = s.Regs[x86.RSP]
		if inst.NumOps >= 1 && inst.Ops[0].Imm > 0 {
			sz := inst.Ops[0].Imm
			s.Regs[x86.RSP].Conc = s.maskAddr(s.Regs[x86.RSP].Conc - sz)
			s.Regs[x86.RSP].Sym = s.Arena.Bin(ESub, wb, s.Regs[x86.RSP].Sym, s.Arena.Const(wb, sz))
		}
		s.PC = nextPC

	case x86.OpSYSCALL:
		// Direct inline `syscall` instruction (used in VMP anti-debug / spoofer direct syscalls).
		// Model as an opaque syscall returning an unknown value in RAX so CFG lifting continues!
		s.writeReg(x86.RAX, 8, SymVal{Conc: 0, Sym: s.Arena.Const(64, 0)})
		s.PC = nextPC

	case x86.OpINT3, x86.OpUD2:
		// Handled cleanly as a trap terminator in TraceBlock.
		s.PC = nextPC

	default:
		return fmt.Errorf("unsupported op %s at 0x%x", inst.Op, pc)
	}
	return nil
}

func (s *ExecState) buildBswapExpr(x ExprID, w uint8) ExprID {
	nBytes := int(w / 8)
	acc := s.Arena.Const(w, 0)
	for i := 0; i < nBytes; i++ {
		b := x
		if i > 0 {
			b = s.Arena.Bin(EShr, w, b, s.Arena.Const(w, uint64(i*8)))
		}
		b = s.Arena.Bin(EAnd, w, b, s.Arena.Const(w, 0xFF))
		dstShift := uint64((nBytes - 1 - i) * 8)
		if dstShift > 0 {
			b = s.Arena.Bin(EShl, w, b, s.Arena.Const(w, dstShift))
		}
		acc = s.Arena.Bin(EOr, w, acc, b)
	}
	return acc
}

func (s *ExecState) stepShiftRotate(inst x86.Inst, nextPC uint64, addrSz uint8) {
	sz := inst.Ops[0].Size
	w := sz * 8
	m := MaskFor(w)
	dst := s.readOp(inst.Ops[0], nextPC, addrSz)
	var cntVal SymVal
	if inst.NumOps >= 2 {
		cntVal = s.readOp(inst.Ops[1], nextPC, addrSz)
	} else {
		cntVal = SymVal{Conc: 1, Sym: s.Arena.Const(8, 1)}
	}

	cmask := uint64(31)
	if w == 64 {
		cmask = 63
	}
	cnt := uint(cntVal.Conc & cmask)
	if cnt == 0 {
		return
	}

	val := dst.Conc & m
	var res uint64
	var sym ExprID
	cntW := s.Arena.Const(w, uint64(cnt))
	_, cntIsConst := s.Arena.IsConst(cntVal.Sym)
	if !cntIsConst {
		cntW = s.Arena.Bin(EAnd, w, s.Arena.Un(EZExt, w, cntVal.Sym), s.Arena.Const(w, cmask))
	}

	switch inst.Op {
	case x86.OpSHL:
		cf := ((val >> (uint(w) - cnt)) & 1) != 0
		res = (val << cnt) & m
		sym = s.Arena.Bin(EShl, w, dst.Sym, cntW)
		s.setFlagsLogic(res, w, sym)
		if cf {
			s.Flags |= x86.FlagCF
		}
		if cnt == 1 && (((res>>(w-1))&1 != 0) != cf) {
			s.Flags |= x86.FlagOF
		}

	case x86.OpSHR:
		cf := ((val >> (cnt - 1)) & 1) != 0
		res = val >> cnt
		sym = s.Arena.Bin(EShr, w, dst.Sym, cntW)
		s.setFlagsLogic(res, w, sym)
		if cf {
			s.Flags |= x86.FlagCF
		}
		if cnt == 1 && (val&(uint64(1)<<(w-1))) != 0 {
			s.Flags |= x86.FlagOF
		}

	case x86.OpSAR:
		sval := int64(SignExtend(val, w, 64))
		cf := ((uint64(sval) >> (cnt - 1)) & 1) != 0
		res = uint64(sval>>cnt) & m
		sym = s.Arena.Bin(ESar, w, dst.Sym, cntW)
		s.setFlagsLogic(res, w, sym)
		if cf {
			s.Flags |= x86.FlagCF
		}

	case x86.OpROL:
		r := cnt % uint(w)
		res = ((val << r) | (val >> (uint(w) - r))) & m
		if r == 0 {
			res = val
		}
		sym = s.Arena.Bin(ERol, w, dst.Sym, cntW)
		cf := (res & 1) != 0
		if cf {
			s.Flags |= x86.FlagCF
		} else {
			s.Flags &^= x86.FlagCF
		}
		if cnt == 1 && (((res>>(w-1))&1 != 0) != cf) {
			s.Flags |= x86.FlagOF
		} else if cnt == 1 {
			s.Flags &^= x86.FlagOF
		}

	case x86.OpROR:
		r := cnt % uint(w)
		res = ((val >> r) | (val << (uint(w) - r))) & m
		if r == 0 {
			res = val
		}
		sym = s.Arena.Bin(ERor, w, dst.Sym, cntW)
		cf := ((res >> (w - 1)) & 1) != 0
		if cf {
			s.Flags |= x86.FlagCF
		} else {
			s.Flags &^= x86.FlagCF
		}
		if cnt == 1 && (((res>>(w-1))&1) != ((res>>(w-2))&1)) {
			s.Flags |= x86.FlagOF
		} else if cnt == 1 {
			s.Flags &^= x86.FlagOF
		}

	case x86.OpRCL:
		cf := uint64(0)
		if (s.Flags & x86.FlagCF) != 0 {
			cf = 1
		}
		cur := val
		rc := cnt % uint(w+1)
		for i := uint(0); i < rc; i++ {
			msb := (cur >> (w - 1)) & 1
			cur = ((cur << 1) | cf) & m
			cf = msb
		}
		res = cur
		if cf != 0 {
			s.Flags |= x86.FlagCF
		} else {
			s.Flags &^= x86.FlagCF
		}
		sym = s.Arena.Const(w, res)

	case x86.OpRCR:
		cf := uint64(0)
		if (s.Flags & x86.FlagCF) != 0 {
			cf = 1
		}
		cur := val
		rc := cnt % uint(w+1)
		for i := uint(0); i < rc; i++ {
			lsb := cur & 1
			cur = (cur >> 1) | (cf << (w - 1))
			cf = lsb
		}
		res = cur & m
		if cf != 0 {
			s.Flags |= x86.FlagCF
		} else {
			s.Flags &^= x86.FlagCF
		}
		sym = s.Arena.Const(w, res)
	}

	s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: res, Sym: sym})
}

func (s *ExecState) stepDoubleShift(inst x86.Inst, nextPC uint64, addrSz uint8) {
	sz := inst.Ops[0].Size
	w := sz * 8
	m := MaskFor(w)
	dst := s.readOp(inst.Ops[0], nextPC, addrSz)
	src := s.readOp(inst.Ops[1], nextPC, addrSz)
	cntVal := s.readOp(inst.Ops[2], nextPC, addrSz)

	cmask := uint64(31)
	if w == 64 {
		cmask = 63
	}
	cnt := uint(cntVal.Conc & cmask)
	if cnt == 0 {
		return
	}
	res := dst.Conc & m
	sym := dst.Sym
	if cnt < uint(w) {
		if inst.Op == x86.OpSHLD {
			cf := ((res >> (uint(w) - cnt)) & 1) != 0
			res = ((res << cnt) | ((src.Conc & m) >> (uint(w) - cnt))) & m
			sym = s.Arena.Bin(EOr, w,
				s.Arena.Bin(EShl, w, dst.Sym, s.Arena.Const(w, uint64(cnt))),
				s.Arena.Bin(EShr, w, src.Sym, s.Arena.Const(w, uint64(uint(w)-cnt))),
			)
			s.setFlagsLogic(res, w, sym)
			if cf {
				s.Flags |= x86.FlagCF
			}
		} else {
			cf := ((res >> (cnt - 1)) & 1) != 0
			res = ((res >> cnt) | ((src.Conc & m) << (uint(w) - cnt))) & m
			sym = s.Arena.Bin(EOr, w,
				s.Arena.Bin(EShr, w, dst.Sym, s.Arena.Const(w, uint64(cnt))),
				s.Arena.Bin(EShl, w, src.Sym, s.Arena.Const(w, uint64(uint(w)-cnt))),
			)
			s.setFlagsLogic(res, w, sym)
			if cf {
				s.Flags |= x86.FlagCF
			}
		}
	}
	s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: res, Sym: sym})
}

func (s *ExecState) stepIMUL(inst x86.Inst, nextPC uint64, addrSz uint8) {
	if inst.NumOps == 1 {
		sz := inst.Ops[0].Size
		w := sz * 8
		a := s.readReg(x86.RAX, sz)
		b := s.readOp(inst.Ops[0], nextPC, addrSz)
		sa := int64(SignExtend(a.Conc, w, 64))
		sb := int64(SignExtend(b.Conc, w, 64))
		switch w {
		case 8:
			prod := uint64(uint16(int16(int8(sa)) * int16(int8(sb))))
			s.writeReg(x86.RAX, 2, SymVal{Conc: prod, Sym: s.Arena.Bin(EIMul, 16, s.Arena.Un(ESExt, 16, a.Sym), s.Arena.Un(ESExt, 16, b.Sym))})
		case 16:
			prod := int32(int16(sa)) * int32(int16(sb))
			s.writeReg(x86.RAX, 2, SymVal{Conc: uint64(uint16(prod)), Sym: s.Arena.Bin(EIMul, 16, a.Sym, b.Sym)})
			s.writeReg(x86.RDX, 2, SymVal{Conc: uint64(uint16(prod >> 16)), Sym: s.Arena.Const(16, uint64(uint16(prod>>16)))})
		case 32:
			prod := int64(int32(sa)) * int64(int32(sb))
			s.writeReg(x86.RAX, 4, SymVal{Conc: uint64(uint32(prod)), Sym: s.Arena.Bin(EIMul, 32, a.Sym, b.Sym)})
			s.writeReg(x86.RDX, 4, SymVal{Conc: uint64(uint32(prod >> 32)), Sym: s.Arena.Const(32, uint64(uint32(prod>>32)))})
		case 64:
			hi, lo := bits.Mul64(uint64(sa), uint64(sb))
			if sa < 0 {
				hi -= uint64(sb)
			}
			if sb < 0 {
				hi -= uint64(sa)
			}
			s.writeReg(x86.RAX, 8, SymVal{Conc: lo, Sym: s.Arena.Bin(EIMul, 64, a.Sym, b.Sym)})
			s.writeReg(x86.RDX, 8, SymVal{Conc: hi, Sym: s.Arena.Const(64, hi)})
		}
		return
	}
	sz := inst.Ops[0].Size
	w := sz * 8
	var a, b SymVal
	if inst.NumOps == 2 {
		a = s.readOp(inst.Ops[0], nextPC, addrSz)
		b = s.readOp(inst.Ops[1], nextPC, addrSz)
	} else {
		a = s.readOp(inst.Ops[1], nextPC, addrSz)
		b = s.readOp(inst.Ops[2], nextPC, addrSz)
		if inst.Ops[2].Kind == x86.OperImm && inst.Ops[2].Size < sz {
			b.Conc = SignExtend(b.Conc, inst.Ops[2].Size*8, w)
			b.Sym = s.Arena.Const(w, b.Conc)
		}
	}
	resConc := (a.Conc * b.Conc) & MaskFor(w)
	resSym := s.Arena.Bin(EIMul, w, a.Sym, b.Sym)
	s.writeOp(inst.Ops[0], nextPC, addrSz, SymVal{Conc: resConc, Sym: resSym})
}

func (s *ExecState) stepMUL(inst x86.Inst, nextPC uint64, addrSz uint8) {
	sz := inst.Ops[0].Size
	w := sz * 8
	a := s.readReg(x86.RAX, sz)
	b := s.readOp(inst.Ops[0], nextPC, addrSz)
	switch w {
	case 8:
		prod := (a.Conc & 0xFF) * (b.Conc & 0xFF)
		s.writeReg(x86.RAX, 2, SymVal{Conc: prod & 0xFFFF, Sym: s.Arena.Bin(EMul, 16, s.Arena.Un(EZExt, 16, a.Sym), s.Arena.Un(EZExt, 16, b.Sym))})
	case 16:
		prod := (a.Conc & 0xFFFF) * (b.Conc & 0xFFFF)
		s.writeReg(x86.RAX, 2, SymVal{Conc: prod & 0xFFFF, Sym: s.Arena.Bin(EMul, 16, a.Sym, b.Sym)})
		s.writeReg(x86.RDX, 2, SymVal{Conc: (prod >> 16) & 0xFFFF, Sym: s.Arena.Const(16, (prod>>16)&0xFFFF)})
	case 32:
		prod := (a.Conc & 0xFFFFFFFF) * (b.Conc & 0xFFFFFFFF)
		s.writeReg(x86.RAX, 4, SymVal{Conc: prod & 0xFFFFFFFF, Sym: s.Arena.Bin(EMul, 32, a.Sym, b.Sym)})
		s.writeReg(x86.RDX, 4, SymVal{Conc: (prod >> 32) & 0xFFFFFFFF, Sym: s.Arena.Const(32, (prod>>32)&0xFFFFFFFF)})
	case 64:
		hi, lo := bits.Mul64(a.Conc, b.Conc)
		s.writeReg(x86.RAX, 8, SymVal{Conc: lo, Sym: s.Arena.Bin(EMul, 64, a.Sym, b.Sym)})
		s.writeReg(x86.RDX, 8, SymVal{Conc: hi, Sym: s.Arena.Const(64, hi)})
	}
}

func (s *ExecState) stepDIV(inst x86.Inst, nextPC uint64, addrSz uint8) error {
	sz := inst.Ops[0].Size
	w := sz * 8
	d := s.readOp(inst.Ops[0], nextPC, addrSz)
	dv := d.Conc & MaskFor(w)
	if dv == 0 {
		// If the divisor is symbolic (e.g. a concrete seed or unread buffer/call return happened
		// to evaluate to 0 along a statically explored branch), preserve the EXACT symbolic
		// division expression (EUDiv/ESDiv) and use concrete divisor 1 so CFG lifting continues!
		if _, isConst := s.Arena.IsConst(d.Sym); isConst {
			return fmt.Errorf("divide by zero at 0x%x", s.PC)
		}
		dv = 1
	}
	lo := s.readReg(x86.RAX, sz)
	hi := s.readReg(x86.RDX, sz)
	if inst.Op == x86.OpDIV {
		var q, r uint64
		switch w {
		case 8:
			num := s.readReg(x86.RAX, 2).Conc
			q, r = num/dv, num%dv
			s.writeReg(x86.RAX, 2, SymVal{Conc: (r << 8) | (q & 0xFF), Sym: s.Arena.Const(16, (r<<8)|(q&0xFF))})
			return nil
		case 16:
			num := ((hi.Conc & 0xFFFF) << 16) | (lo.Conc & 0xFFFF)
			q, r = num/dv, num%dv
		case 32:
			num := ((hi.Conc & 0xFFFFFFFF) << 32) | (lo.Conc & 0xFFFFFFFF)
			q, r = num/dv, num%dv
		case 64:
			if hi.Conc >= dv {
				q, r = lo.Conc/dv, lo.Conc%dv
			} else {
				q, r = bits.Div64(hi.Conc, lo.Conc, dv)
			}
		}
		qSym := s.Arena.Bin(EUDiv, w, lo.Sym, d.Sym)
		rSym := s.Arena.Bin(ESub, w, lo.Sym, s.Arena.Bin(EMul, w, qSym, d.Sym))
		s.writeReg(x86.RAX, sz, SymVal{Conc: q & MaskFor(w), Sym: qSym})
		s.writeReg(x86.RDX, sz, SymVal{Conc: r & MaskFor(w), Sym: rSym})
	} else {
		sd := int64(SignExtend(dv, w, 64))
		sl := int64(SignExtend(lo.Conc, w, 64))
		q := uint64(sl / sd)
		r := uint64(sl % sd)
		qSym := s.Arena.Bin(ESDiv, w, lo.Sym, d.Sym)
		rSym := s.Arena.Bin(ESub, w, lo.Sym, s.Arena.Bin(EIMul, w, qSym, d.Sym))
		s.writeReg(x86.RAX, sz, SymVal{Conc: q & MaskFor(w), Sym: qSym})
		s.writeReg(x86.RDX, sz, SymVal{Conc: r & MaskFor(w), Sym: rSym})
	}
	return nil
}

func (s *ExecState) stepStringOp(inst x86.Inst, addrSz uint8) {
	sz := inst.OpSize
	if sz == 0 {
		sz = 1
	}
	stepDelta := int64(sz)
	if (s.Flags & x86.FlagDF) != 0 {
		stepDelta = -stepDelta
	}
	count := uint64(1)
	if inst.Rep != 0 {
		count = s.readReg(x86.RCX, addrSz).Conc
		if count > 4096 {
			count = 4096
		}
	}
	for i := uint64(0); i < count; i++ {
		rsi := s.Regs[x86.RSI]
		rdi := s.Regs[x86.RDI]
		switch inst.Op {
		case x86.OpMOVS:
			v := s.readMem(rsi.Conc, rsi.Sym, sz, x86.SegDS)
			s.writeMem(rdi.Conc, rdi.Sym, sz, x86.SegES, v)
		case x86.OpSTOS:
			v := s.readReg(x86.RAX, sz)
			s.writeMem(rdi.Conc, rdi.Sym, sz, x86.SegES, v)
		case x86.OpLODS:
			v := s.readMem(rsi.Conc, rsi.Sym, sz, x86.SegDS)
			s.writeReg(x86.RAX, sz, v)
		case x86.OpSCAS:
			a := s.readReg(x86.RAX, sz)
			b := s.readMem(rdi.Conc, rdi.Sym, sz, x86.SegES)
			diff := s.Arena.Bin(ESub, sz*8, a.Sym, b.Sym)
			s.setFlagsSub(a.Conc, b.Conc, 0, sz*8, a.Sym, b.Sym, diff)
		case x86.OpCMPS:
			a := s.readMem(rsi.Conc, rsi.Sym, sz, x86.SegDS)
			b := s.readMem(rdi.Conc, rdi.Sym, sz, x86.SegES)
			diff := s.Arena.Bin(ESub, sz*8, a.Sym, b.Sym)
			s.setFlagsSub(a.Conc, b.Conc, 0, sz*8, a.Sym, b.Sym, diff)
		}
		deltaC := uint64(stepDelta)
		if inst.Op == x86.OpMOVS || inst.Op == x86.OpLODS || inst.Op == x86.OpCMPS {
			s.Regs[x86.RSI] = SymVal{
				Conc: (rsi.Conc + deltaC) & MaskFor(s.WordBits),
				Sym:  s.Arena.Bin(EAdd, s.WordBits, rsi.Sym, s.Arena.Const(s.WordBits, deltaC)),
			}
		}
		if inst.Op == x86.OpMOVS || inst.Op == x86.OpSTOS || inst.Op == x86.OpSCAS || inst.Op == x86.OpCMPS {
			s.Regs[x86.RDI] = SymVal{
				Conc: (rdi.Conc + deltaC) & MaskFor(s.WordBits),
				Sym:  s.Arena.Bin(EAdd, s.WordBits, rdi.Sym, s.Arena.Const(s.WordBits, deltaC)),
			}
		}
		if inst.Rep != 0 {
			c := s.readReg(x86.RCX, addrSz)
			nc := (c.Conc - 1) & MaskFor(addrSz*8)
			s.writeReg(x86.RCX, addrSz, SymVal{Conc: nc, Sym: s.Arena.Bin(ESub, addrSz*8, c.Sym, s.Arena.Const(addrSz*8, 1))})
			if inst.Op == x86.OpSCAS || inst.Op == x86.OpCMPS {
				zf := (s.Flags & x86.FlagZF) != 0
				if (inst.Rep == x86.RepE && !zf) || (inst.Rep == x86.RepNE && zf) {
					break
				}
			}
		}
	}
}

func (s *ExecState) stepBasicSSE(inst x86.Inst, nextPC uint64, addrSz uint8) {
	isXMM := func(op x86.Operand) bool {
		return op.Kind == x86.OperReg && op.Reg >= x86.XMM0 && op.Reg <= x86.XMM15
	}
	readXMMOp := func(op x86.Operand) [2]uint64 {
		if isXMM(op) {
			return s.XMM[op.Reg-x86.XMM0]
		}
		if op.Kind == x86.OperMem {
			ea := s.calcEA(op, nextPC, addrSz)
			if op.Size == 16 {
				return [2]uint64{s.readConcMem(ea.Conc, 8), s.readConcMem(ea.Conc+8, 8)}
			}
			return [2]uint64{s.readConcMem(ea.Conc, op.Size), 0}
		}
		if op.Kind == x86.OperReg {
			return [2]uint64{s.readReg(op.Reg, op.Size).Conc, 0}
		}
		return [2]uint64{}
	}
	switch inst.Op {
	case x86.OpMOVDQU, x86.OpMOVDQA, x86.OpMOVUPS, x86.OpMOVAPS, x86.OpMOVQ, x86.OpMOVD,
		x86.OpMOVSD, x86.OpMOVSS:
		v := readXMMOp(inst.Ops[1])
		if isXMM(inst.Ops[0]) {
			s.XMM[inst.Ops[0].Reg-x86.XMM0] = v
		} else if inst.Ops[0].Kind == x86.OperMem {
			ea := s.calcEA(inst.Ops[0], nextPC, addrSz)
			if inst.Ops[0].Size == 16 {
				s.writeConcMem(ea.Conc, 8, v[0])
				s.writeConcMem(ea.Conc+8, 8, v[1])
			} else if inst.Ops[0].Size > 0 {
				s.writeConcMem(ea.Conc, inst.Ops[0].Size, v[0])
			}
		} else if inst.Ops[0].Kind == x86.OperReg {
			sz := inst.Ops[0].Size
			s.writeReg(inst.Ops[0].Reg, sz, SymVal{Conc: v[0], Sym: s.Arena.Const(sz*8, v[0])})
		}
	case x86.OpPCMPEQB:
		if isXMM(inst.Ops[0]) {
			a := s.XMM[inst.Ops[0].Reg-x86.XMM0]
			b := readXMMOp(inst.Ops[1])
			var r [2]uint64
			for lane := 0; lane < 2; lane++ {
				for byteIdx := uint(0); byteIdx < 8; byteIdx++ {
					ba := (a[lane] >> (byteIdx * 8)) & 0xFF
					bb := (b[lane] >> (byteIdx * 8)) & 0xFF
					if ba == bb {
						r[lane] |= 0xFF << (byteIdx * 8)
					}
				}
			}
			s.XMM[inst.Ops[0].Reg-x86.XMM0] = r
		}
	case x86.OpPMOVMSKB:
		if inst.Ops[0].Kind == x86.OperReg && isXMM(inst.Ops[1]) {
			v := s.XMM[inst.Ops[1].Reg-x86.XMM0]
			var mask uint64
			for byteIdx := uint(0); byteIdx < 8; byteIdx++ {
				if ((v[0] >> (byteIdx*8 + 7)) & 1) != 0 {
					mask |= 1 << byteIdx
				}
				if ((v[1] >> (byteIdx*8 + 7)) & 1) != 0 {
					mask |= 1 << (byteIdx + 8)
				}
			}
			s.writeReg(inst.Ops[0].Reg, 4, SymVal{Conc: mask, Sym: s.Arena.Const(32, mask)})
		}
	case x86.OpPXOR:
		if isXMM(inst.Ops[0]) {
			a := s.XMM[inst.Ops[0].Reg-x86.XMM0]
			b := readXMMOp(inst.Ops[1])
			s.XMM[inst.Ops[0].Reg-x86.XMM0] = [2]uint64{a[0] ^ b[0], a[1] ^ b[1]}
		}
	case x86.OpPOR:
		if isXMM(inst.Ops[0]) {
			a := s.XMM[inst.Ops[0].Reg-x86.XMM0]
			b := readXMMOp(inst.Ops[1])
			s.XMM[inst.Ops[0].Reg-x86.XMM0] = [2]uint64{a[0] | b[0], a[1] | b[1]}
		}
	case x86.OpPAND:
		if isXMM(inst.Ops[0]) {
			a := s.XMM[inst.Ops[0].Reg-x86.XMM0]
			b := readXMMOp(inst.Ops[1])
			s.XMM[inst.Ops[0].Reg-x86.XMM0] = [2]uint64{a[0] & b[0], a[1] & b[1]}
		}
	case x86.OpPANDN:
		if isXMM(inst.Ops[0]) {
			a := s.XMM[inst.Ops[0].Reg-x86.XMM0]
			b := readXMMOp(inst.Ops[1])
			s.XMM[inst.Ops[0].Reg-x86.XMM0] = [2]uint64{(^a[0]) & b[0], (^a[1]) & b[1]}
		}
	case x86.OpPSRLDQ:
		if isXMM(inst.Ops[0]) && inst.NumOps >= 2 {
			a := s.XMM[inst.Ops[0].Reg-x86.XMM0]
			shift := inst.Ops[1].Imm
			var r [2]uint64
			if shift < 8 {
				r[0] = (a[0] >> (shift * 8)) | (a[1] << ((8 - shift) * 8))
				r[1] = a[1] >> (shift * 8)
			} else if shift < 16 {
				r[0] = a[1] >> ((shift - 8) * 8)
			}
			s.XMM[inst.Ops[0].Reg-x86.XMM0] = r
		}
	case x86.OpPSLLDQ:
		if isXMM(inst.Ops[0]) && inst.NumOps >= 2 {
			a := s.XMM[inst.Ops[0].Reg-x86.XMM0]
			shift := inst.Ops[1].Imm
			var r [2]uint64
			if shift < 8 {
				r[1] = (a[1] << (shift * 8)) | (a[0] >> ((8 - shift) * 8))
				r[0] = a[0] << (shift * 8)
			} else if shift < 16 {
				r[1] = a[0] << ((shift - 8) * 8)
			}
			s.XMM[inst.Ops[0].Reg-x86.XMM0] = r
		}
	case x86.OpPSRLQ:
		if isXMM(inst.Ops[0]) && inst.NumOps >= 2 {
			a := s.XMM[inst.Ops[0].Reg-x86.XMM0]
			sh := inst.Ops[1].Imm
			if sh >= 64 {
				s.XMM[inst.Ops[0].Reg-x86.XMM0] = [2]uint64{0, 0}
			} else {
				s.XMM[inst.Ops[0].Reg-x86.XMM0] = [2]uint64{a[0] >> sh, a[1] >> sh}
			}
		}
	case x86.OpPSLLQ:
		if isXMM(inst.Ops[0]) && inst.NumOps >= 2 {
			a := s.XMM[inst.Ops[0].Reg-x86.XMM0]
			sh := inst.Ops[1].Imm
			if sh >= 64 {
				s.XMM[inst.Ops[0].Reg-x86.XMM0] = [2]uint64{0, 0}
			} else {
				s.XMM[inst.Ops[0].Reg-x86.XMM0] = [2]uint64{a[0] << sh, a[1] << sh}
			}
		}
	}
}
