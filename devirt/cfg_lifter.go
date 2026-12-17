package devirt

import (
	"fmt"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/x86"
)

const (
	// Maximum reachable basic blocks per function to prevent runaway exploration
	// on pathological or obfuscated jump tables.
	cfgMaxBlocks = 512
	// Step budget per basic block trace (handles C=100 LUT handlers comfortably).
	cfgMaxStepsPerBlock = 350_000
	// Maximum inline external calls chained inside a single basic block (handles large
	// C++ string/array initializers that call a helper 150-300 times in one block).
	cfgMaxCallsPerBlock = 512
)

// cfgBlockKey uniquely identifies a lifted CFG basic block in the worklist:
//   - For VM blocks (inVM=true): (VIP, handlerPC, true)
//   - For native / Mutation blocks (inVM=false): (nativePC, 0, false)
type cfgBlockKey struct {
	key       uint64 // VIP (when inVM) or native PC (when !inVM)
	handlerPC uint64 // handler entry PC when inVM, 0 otherwise
	inVM      bool
}

type cfgWorkItem struct {
	bbID    int
	state   *ExecState
	isEntry bool // entry block keeps initial ERegIn without ResetBlockSymbols
}

// LiftFunction performs worklist-based CFG lifting for a single VMP-protected
// function (Mutation, Virtualization, or Ultra, on both x64 and x86).
//
// It explores all reachable basic blocks keyed by (VIP, handlerPC) inside a VM
// or native PC outside a VM:
//   - Splits cleanly on conditional branches (`TermBr` with symbolic `Cond`,
//     `TrueBB`, `FalseBB`), enqueueing both targets with cloned concrete+symbolic states.
//   - Detects loop back-edges and diamond merges via the block-key map without
//     infinite unrolling, resetting each non-entry block's symbolic inputs to
//     fresh `ERegIn(w, reg)` so every block computes parallel `OutRegs` relative
//     to its own entry registers.
//   - Stitches external native calls (`StmtCall` for `vExit -> callee -> VM re-entry`
//     and native calls inside Mutation) inline into the current basic block so
//     `ECallRet(w, callIdx, reg)` lines up 1:1 with `StmtCall` indices in `Stmts`.
//   - Sets `IRFunc.Complete = true` ONLY when 100% of reachable blocks terminate
//     cleanly (`TermJmp`, `TermBr`, or `TermRet`) with zero unknown/unsafe ops;
//     otherwise preserves all partially lifted blocks and sets a clear `Diag`.
func LiftFunction(img *pe.Image, cand CandidateFunc, cache *LUTCache) (*IRFunc, error) {
	if img == nil {
		return nil, fmt.Errorf("devirt.LiftFunction: nil PE image")
	}
	return LiftFunctionWithVMP(img, img.ClassifyVMP(), cand, cache)
}

// LiftFunctionWithVMP performs worklist-based CFG lifting using a pre-classified
// VMPSectionInfo (essential after unpack/IAT repair has restored EntryPoint to OEP
// and moved Import/IAT directories out of randomized VMP sections like .7Je / .'O%).
func LiftFunctionWithVMP(img *pe.Image, vmpInfo pe.VMPSectionInfo, cand CandidateFunc, cache *LUTCache) (*IRFunc, error) {
	if img == nil {
		return nil, fmt.Errorf("devirt.LiftFunction: nil PE image")
	}
	if cache == nil {
		cache = NewLUTCache()
	}
	if len(vmpInfo.VMPIndices) == 0 {
		vmpInfo = img.ClassifyVMP()
	}

	arena := NewExprArena()
	fn := NewIRFunc(cand.EntryRVA, cand.Kind, img.Is64, arena)
	fn.Complete = true // cleared if any reachable block hits an unknown/unsafe exit

	entryState, err := NewFuncExecState(img, vmpInfo, cand, arena, cache)
	if err != nil {
		fn.MarkIncomplete(fmt.Sprintf("init exec state failed: %v", err))
		return fn, nil
	}

	entryKey := makeBlockKey(entryState, img.ImageBase+uint64(cand.EntryRVA))
	entryBB := fn.NewBlock(entryKey.key)

	keyToBB := make(map[cfgBlockKey]int, 32)
	keyToBB[entryKey] = entryBB.ID

	lifted := make(map[int]bool, 32)
	worklist := []cfgWorkItem{
		{
			bbID:    entryBB.ID,
			state:   entryState,
			isEntry: true,
		},
	}

	// enqueueTarget resolves or allocates a target IRBlock for succState/succKey
	// and pushes it onto the worklist if not yet lifted.
	enqueueTarget := func(succState *ExecState, succKeyVal uint64) (int, bool) {
		if succState == nil {
			return -1, false
		}
		k := makeBlockKey(succState, succKeyVal)
		if existingID, ok := keyToBB[k]; ok {
			return existingID, true
		}
		// Inside a VM, if a branch or back-edge lands on the exact same bytecode VIP
		// (even via a different post-vJmp trampoline handlerPC), treat it as the same
		// CFG block header so loops converge cleanly!
		if k.inVM {
			for ek, eid := range keyToBB {
				if ek.inVM && ek.key == k.key {
					return eid, true
				}
			}
		}
		if len(fn.Blocks) >= cfgMaxBlocks {
			fn.MarkIncomplete(fmt.Sprintf("CFG block limit (%d) reached at key 0x%x", cfgMaxBlocks, k.key))
			return -1, false
		}
		newBB := fn.NewBlock(k.key)
		keyToBB[k] = newBB.ID
		worklist = append(worklist, cfgWorkItem{
			bbID:    newBB.ID,
			state:   succState,
			isEntry: false,
		})
		return newBB.ID, true
	}

	for len(worklist) > 0 {
		item := worklist[0]
		worklist = worklist[1:]

		if lifted[item.bbID] {
			continue
		}
		lifted[item.bbID] = true

		bb := fn.Blocks[item.bbID]
		st := item.state

		if !item.isEntry {
			st.ResetBlockSymbols(arena)
		}
		// Reset per-block call index so StmtCall 0-based indexing matches ECallRet.Imm inside this block.
		st.CallCount = 0

		// Instruct TraceBlock to stop on an unconditional vJmp only when hitting a previously
		// discovered CFG block key (loop back-edge or diamond merge), avoiding spurious splits
		// across straight-line VMP bytecode chunks!
		st.StopAtKey = func(vip, handlerPC uint64) bool {
			if _, ok := keyToBB[cfgBlockKey{key: vip, handlerPC: handlerPC, inVM: true}]; ok {
				return true
			}
			// Also match by VIP regardless of handlerPC if the same VIP is an existing block header.
			for k := range keyToBB {
				if k.inVM && k.key == vip {
					return true
				}
			}
			return false
		}

		liftSingleBlock(fn, bb, st, enqueueTarget)
	}

	// Final completeness verification across all reachable blocks.
	if len(fn.Blocks) == 0 {
		fn.MarkIncomplete("no basic blocks lifted")
	}
	for _, bb := range fn.Blocks {
		if bb == nil {
			continue
		}
		switch bb.Term {
		case TermRet:
			// clean
		case TermJmp:
			if bb.TrueBB < 0 || bb.TrueBB >= len(fn.Blocks) {
				fn.MarkIncomplete(fmt.Sprintf("BB%d has invalid jmp target %d", bb.ID, bb.TrueBB))
			}
		case TermBr:
			if bb.Cond == ExprInvalid || bb.TrueBB < 0 || bb.TrueBB >= len(fn.Blocks) || bb.FalseBB < 0 || bb.FalseBB >= len(fn.Blocks) {
				fn.MarkIncomplete(fmt.Sprintf("BB%d has invalid branch target or condition", bb.ID))
			}
		case TermIndirect:
			fn.MarkIncomplete(fmt.Sprintf("BB%d terminates in unresolved indirect transfer", bb.ID))
		default:
			fn.MarkIncomplete(fmt.Sprintf("BB%d has unknown terminator %d", bb.ID, bb.Term))
		}
	}

	return fn, nil
}

// makeBlockKey constructs a stable worklist identity for an ExecState.
func makeBlockKey(st *ExecState, keyVal uint64) cfgBlockKey {
	if st == nil {
		return cfgBlockKey{key: keyVal}
	}
	if keyVal == 0 {
		keyVal = st.CurrentKey()
	}
	if st.InVM {
		return cfgBlockKey{
			key:       keyVal,
			handlerPC: st.PC,
			inVM:      true,
		}
	}
	return cfgBlockKey{
		key:       keyVal,
		handlerPC: 0,
		inVM:      false,
	}
}

// liftSingleBlock traces a single IRBlock starting from st, stitching any inline
// external CALLs (vExit -> callee -> return/VM re-entry or native Mutation calls)
// directly into bb.Stmts while keeping ECallRet.Imm synchronized with StmtCall index.
func liftSingleBlock(
	fn *IRFunc,
	bb *IRBlock,
	st *ExecState,
	enqueueTarget func(succState *ExecState, succKeyVal uint64) (int, bool),
) {
	var allStmts []IRStmt
	cur := st

	for callChain := 0; callChain <= cfgMaxCallsPerBlock; callChain++ {
		tr := cur.TraceBlock(cfgMaxStepsPerBlock)
		fn.HandlerCount += tr.HandlerCount
		fn.LUTSynthCount += tr.LUTSynthCount

		if len(tr.Stmts) > 0 {
			allStmts = append(allStmts, tr.Stmts...)
		}

		switch tr.ExitKind {
		case ExitRet:
			bb.Stmts = allStmts
			bb.OutRegs = sanitizeOutRegs(fn, tr.OutRegs)
			bb.Term = TermRet
			bb.StackPop = tr.StackPop
			return

		case ExitJmp:
			bb.Stmts = allStmts
			bb.OutRegs = sanitizeOutRegs(fn, tr.OutRegs)
			targetID, ok := enqueueTarget(tr.TrueState, tr.TrueKey)
			if !ok {
				bb.Term = TermIndirect
				fn.MarkIncomplete(fmt.Sprintf("BB%d failed to enqueue jmp target 0x%x", bb.ID, tr.TrueKey))
				return
			}
			bb.Term = TermJmp
			bb.TrueBB = targetID
			bb.FalseBB = -1
			return

		case ExitCondBr:
			bb.Stmts = allStmts
			bb.OutRegs = sanitizeOutRegs(fn, tr.OutRegs)
			trueID, okT := enqueueTarget(tr.TrueState, tr.TrueKey)
			falseID, okF := enqueueTarget(tr.FalseState, tr.FalseKey)
			if !okT || !okF || tr.Cond == ExprInvalid {
				bb.Term = TermIndirect
				bb.Cond = tr.Cond
				fn.MarkIncomplete(fmt.Sprintf("BB%d conditional branch missing target (T=0x%x, F=0x%x)", bb.ID, tr.TrueKey, tr.FalseKey))
				return
			}
			bb.Term = TermBr
			bb.Cond = tr.Cond
			bb.TrueBB = trueID
			bb.FalseBB = falseID
			return

		case ExitCall:
			// Check for tail-call where return address is directly RetSentinel:
			// after StmtCall, return immediately with RAX/EAX = ECallRet(callIdx, RAX)!
			if tr.CallInfo.ReturnPC == cur.Roles.RetSentinel {
				bb.Stmts = allStmts
				var outRegs [16]ExprID
				if tr.TrueState != nil {
					outRegs = tr.TrueState.ExtractVMOutRegs()
				} else {
					outRegs[x86.RAX] = fn.Arena.CallRet(fn.WordBits(), tr.CallInfo.CallIdx, x86.RAX)
				}
				bb.OutRegs = sanitizeOutRegs(fn, outRegs)
				bb.Term = TermRet
				bb.StackPop = tr.StackPop
				return
			}
			// Continue lifting the post-call continuation (native code OR `.text` VM re-entry stub!)
			// directly into the same basic block so ECallRet(callIdx, reg) matches StmtCall #callIdx.
			if tr.TrueState == nil || callChain == cfgMaxCallsPerBlock {
				bb.Stmts = allStmts
				bb.OutRegs = sanitizeOutRegs(fn, tr.OutRegs)
				bb.Term = TermIndirect
				fn.MarkIncomplete(fmt.Sprintf("BB%d call continuation unavailable or call chain limit reached at 0x%x", bb.ID, tr.EndPC))
				return
			}
			cur = tr.TrueState
			// Clear Stmts/counters on continuation state (already accumulated into allStmts & fn counts);
			// preserve CallCount and ECallRet bindings in cur.Regs!
			cur.Stmts = nil
			cur.HandlerCount = 0
			cur.LUTSynthCount = 0
			continue

		case ExitIndirect:
			bb.Stmts = allStmts
			bb.OutRegs = sanitizeOutRegs(fn, tr.OutRegs)
			bb.Term = TermIndirect
			bb.Cond = tr.Cond
			msg := fmt.Sprintf("BB%d unresolved indirect control transfer at 0x%x", bb.ID, tr.EndPC)
			if tr.Err != nil {
				msg = fmt.Sprintf("BB%d %v", bb.ID, tr.Err)
			}
			fn.MarkIncomplete(msg)
			return

		case ExitStepLimit:
			bb.Stmts = allStmts
			bb.OutRegs = sanitizeOutRegs(fn, tr.OutRegs)
			bb.Term = TermIndirect
			msg := fmt.Sprintf("BB%d step limit exceeded at 0x%x", bb.ID, tr.EndPC)
			if tr.Err != nil {
				msg = fmt.Sprintf("BB%d %v", bb.ID, tr.Err)
			}
			fn.MarkIncomplete(msg)
			return

		case ExitError, ExitUnknown:
			bb.Stmts = allStmts
			bb.OutRegs = sanitizeOutRegs(fn, tr.OutRegs)
			bb.Term = TermIndirect
			msg := fmt.Sprintf("BB%d lifting error at 0x%x", bb.ID, tr.EndPC)
			if tr.Err != nil {
				msg = fmt.Sprintf("BB%d %v", bb.ID, tr.Err)
			}
			fn.MarkIncomplete(msg)
			return
		}
	}
}

// sanitizeOutRegs cleans OutRegs according to the codegen contract:
//   - Drops registers >= NumRegs (8 on x86, 16 on x64).
//   - Drops RSP/ESP unless it holds a meaningful non-stack-frame expression (never clobber
//     caller RSP in generated code; stdcall pops are carried via IRBlock.StackPop!).
//   - Drops identity self-assignments OutRegs[r] == ERegIn(WordBits, r).
func sanitizeOutRegs(fn *IRFunc, raw [16]ExprID) [16]ExprID {
	var out [16]ExprID
	wb := fn.WordBits()
	numRegs := fn.NumRegs()
	for r := 0; r < numRegs; r++ {
		if r == x86.RSP {
			continue
		}
		id := raw[r]
		if id == ExprInvalid {
			continue
		}
		if fn.Arena != nil {
			e := fn.Arena.Get(id)
			if e.Op == ERegIn && e.Aux == uint8(r) && e.Width == wb {
				continue
			}
		}
		out[r] = id
	}
	return out
}
