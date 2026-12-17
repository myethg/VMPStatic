package devirt

import (
	"fmt"
	"sort"
	"strings"

	"github.com/notsnakesilent/VMPStatic/pe"
	"github.com/notsnakesilent/VMPStatic/x86"
)

// FormatPseudocode renders a Hex-Rays / IDA-Pro style C pseudocode file (`.c`)
// for all lifted functions (BOTH complete and partial/unpatched!), resolving:
//   - Win64 (`a1=rcx, a2=rdx, a3=r8, a4=r9`) and x86 (`a1=[esp+4], a2=[esp+8], ...`) parameters,
//   - IAT API names from `img.Imports` (and optional `stubNames` from `WinEnv.StubToAPI`),
//   - ASCII/UTF-16 string literals in `.rdata`/`.data` referenced by constant VAs,
//   - structured `if (...) goto loc_BB;`, loops, `mem` casts (`*(uint32_t *)(...)`), and `return ...;`,
//   - plus inline de-mutated / VM-lifted comments for partial blocks so every discovered function is readable!
func FormatPseudocode(funcs []*IRFunc, img *pe.Image, stubNames map[uint64]string) string {
	var sb strings.Builder
	iatMap := buildIATMap(img)
	for va, name := range stubNames {
		if _, exists := iatMap[va]; !exists {
			iatMap[va] = name
		}
	}

	completeCnt, partialCnt, totalHandlers, totalLUTs := 0, 0, 0, 0
	for _, fn := range funcs {
		if fn == nil {
			continue
		}
		if fn.Complete {
			completeCnt++
		} else {
			partialCnt++
		}
		totalHandlers += fn.HandlerCount
		totalLUTs += fn.LUTSynthCount
	}

	sb.WriteString("/* ==========================================================================\n")
	sb.WriteString(" * VMPStatic Decompiler Output (Hex-Rays / IDA-Pro Style Pseudocode)\n")
	if img != nil {
		arch := "x86 (PE32)"
		if img.Is64 {
			arch = "x64 (PE32+)"
		}
		fmt.Fprintf(&sb, " * Target Arch : %s | ImageBase: 0x%X | EntryPoint RVA: 0x%X\n",
			arch, img.ImageBase, img.EntryPoint)
	}
	fmt.Fprintf(&sb, " * Functions   : %d total (%d complete, %d partial) | VM Handlers: %d | LUTs: %d\n",
		len(funcs), completeCnt, partialCnt, totalHandlers, totalLUTs)
	sb.WriteString(" * ========================================================================== */\n\n")
	sb.WriteString("#include <stdint.h>\n#include <stddef.h>\n\n")

	for i, fn := range funcs {
		if fn == nil {
			continue
		}
		formatFuncPseudocode(&sb, fn, img, iatMap)
		if i+1 < len(funcs) {
			sb.WriteByte('\n')
		}
	}
	return sb.String()
}

type pseudoCtx struct {
	fn     *IRFunc
	img    *pe.Image
	iatMap map[uint64]string
	is64   bool
	wb     uint8
	// Parameter renaming: on entry block (BB0) or single-block funcs, map arg regs / stack slots -> a1..a6
	argMap   map[uint8]string
	stackArg map[int64]string
}

func newPseudoCtx(fn *IRFunc, img *pe.Image, iatMap map[uint64]string) *pseudoCtx {
	p := &pseudoCtx{
		fn:       fn,
		img:      img,
		iatMap:   iatMap,
		is64:     fn.Is64,
		wb:       fn.WordBits(),
		argMap:   make(map[uint8]string, 4),
		stackArg: make(map[int64]string, 8),
	}
	if fn.Is64 {
		p.argMap[x86.RCX] = "a1"
		p.argMap[x86.RDX] = "a2"
		p.argMap[x86.R8] = "a3"
		p.argMap[x86.R9] = "a4"
		for i := int64(0); i < 4; i++ {
			p.stackArg[0x28+i*8] = fmt.Sprintf("a%d", 5+i)
		}
	} else {
		for i := int64(1); i <= 8; i++ {
			p.stackArg[i*4] = fmt.Sprintf("a%d", i)
		}
	}
	return p
}

func formatFuncPseudocode(sb *strings.Builder, fn *IRFunc, img *pe.Image, iatMap map[uint64]string) {
	va := uint64(fn.EntryRVA)
	if img != nil {
		va = img.ImageBase + uint64(fn.EntryRVA)
	}
	p := newPseudoCtx(fn, img, iatMap)

	status := "COMPLETE"
	if !fn.Complete {
		status = "PARTIAL"
	}
	fmt.Fprintf(sb, "//-----------------------------------------------------------------------------\n")
	fmt.Fprintf(sb, "// VA: 0x%X (RVA: 0x%X) | Protection: %s | Status: %s | Blocks: %d | Handlers: %d | LUTs: %d\n",
		va, fn.EntryRVA, fn.Kind.String(), status, len(fn.Blocks), fn.HandlerCount, fn.LUTSynthCount)
	if apis, strs := p.collectSummaryArtifacts(); len(apis) > 0 || len(strs) > 0 {
		if len(apis) > 0 {
			fmt.Fprintf(sb, "// Calls  : %s\n", strings.Join(apis, ", "))
		}
		if len(strs) > 0 {
			fmt.Fprintf(sb, "// Strings: %s\n", strings.Join(strs, ", "))
		}
	}
	if fn.Diag != "" {
		fmt.Fprintf(sb, "// Note   : %s\n", fn.Diag)
	}

	// Infer used parameter list from expressions in BB0 (and across all blocks for stack args).
	params := p.inferParams()
	retType := "int64_t"
	callConv := "__fastcall"
	if !fn.Is64 {
		retType = "int32_t"
		callConv = "__cdecl"
		for _, bb := range fn.Blocks {
			if bb != nil && bb.Term == TermRet && bb.StackPop > 0 {
				callConv = "__stdcall"
				break
			}
		}
	}
	fmt.Fprintf(sb, "%s %s sub_%X(%s)\n{\n", retType, callConv, va, strings.Join(params, ", "))

	if len(fn.Blocks) == 0 {
		sb.WriteString("    // <no IR blocks recovered>\n    return 0;\n}\n")
		return
	}

	// Build predecessor counts so we only emit labels for jump targets.
	targetCount := make(map[int]int, len(fn.Blocks))
	for _, bb := range fn.Blocks {
		if bb == nil {
			continue
		}
		for _, s := range bb.Successors() {
			targetCount[s]++
		}
	}

	// Declare working locals if multi-block or calls exist.
	hasCalls := false
	for _, bb := range fn.Blocks {
		if bb == nil {
			continue
		}
		for _, st := range bb.Stmts {
			if st.Kind == StmtCall {
				hasCalls = true
				break
			}
		}
	}
	if len(fn.Blocks) > 1 || hasCalls {
		wordType := "uint64_t"
		if !fn.Is64 {
			wordType = "uint32_t"
		}
		fmt.Fprintf(sb, "    %s v_ret = 0;\n", wordType)
	}

	// Compute per-block live-in registers across the CFG so dead scratch/obfuscation assignments
	// (like `r10 = 0x448a0609; r11 = call0_r11;` never read by any successor!) are omitted from
	// the C pseudocode, matching Hex-Rays dead-variable elimination!
	liveIn := computeBlockLiveRegs(fn)

	numRegs := fn.NumRegs()
	for bi, bb := range fn.Blocks {
		if bb == nil {
			continue
		}
		if bi > 0 || targetCount[bb.ID] > 0 {
			if bb.KeyVIP != 0 {
				fmt.Fprintf(sb, "loc_%d: // key=0x%X\n", bb.ID, bb.KeyVIP)
			} else {
				fmt.Fprintf(sb, "loc_%d:\n", bb.ID)
			}
		}

		// Collect pre-call register arguments so `call API(rcx, rdx, r8, r9)` prints like Hex-Rays!
		// Also collapse runs of >24 consecutive StmtStores (e.g. unrolled 624-word mt19937 table init!)
		// into a compact summary comment so the output stays crisp and AI-readable.
		pendingRegVals := make(map[uint8]ExprID, 8)
		callIdx := 0
		consecStores := 0
		suppressedStores := 0
		flushSuppressed := func() {
			if suppressedStores > 0 {
				fmt.Fprintf(sb, "    // ... (%d additional consecutive memory stores collapsed — e.g. table/buffer init)\n", suppressedStores)
				suppressedStores = 0
			}
		}
		for _, st := range bb.Stmts {
			if st.Kind != StmtStore {
				flushSuppressed()
				consecStores = 0
			}
			switch st.Kind {
			case StmtAssign:
				if st.DstSlot >= 0 {
					fmt.Fprintf(sb, "    %s v%d = %s;\n", cTypeForWidth(st.Width, p.wb), st.DstSlot, p.expr(st.Val, bi == 0))
				} else {
					pendingRegVals[st.DstReg] = st.Val
				}
			case StmtStore:
				w := st.Width
				if w == 0 {
					w = p.wb
				}
				// Skip pure-stack spills of internal symbolic stack addresses (noise from frame save/restore).
				if p.isInternalStackSpill(st.Addr) {
					continue
				}
				consecStores++
				if consecStores > 24 {
					suppressedStores++
					continue
				}
				addrStr := p.expr(st.Addr, bi == 0)
				valStr := p.exprWithStringHint(st.Val, bi == 0)
				if len(valStr) > 280 {
					// Keep AI-friendly concise line for unrolled PRNG/table loops (e.g. mt19937 624-word init).
					valStr = valStr[:260] + " /* ... */"
				}
				segNote := ""
				if sn := SegName(st.Seg); sn != "" {
					segNote = fmt.Sprintf(" /* %s: */", sn)
				}
				fmt.Fprintf(sb, "    *(%s *)(%s)%s = %s;\n", cTypeForWidth(w, p.wb), addrStr, segNote, valStr)
			case StmtCall:
				callee := p.formatCallee(st)
				var callArgs []string
				if fn.Is64 {
					argOrder := []uint8{x86.RCX, x86.RDX, x86.R8, x86.R9}
					lastPresent := -1
					for k, r := range argOrder {
						if _, ok := pendingRegVals[r]; ok {
							lastPresent = k
						}
					}
					for k := 0; k <= lastPresent; k++ {
						if id, ok := pendingRegVals[argOrder[k]]; ok {
							callArgs = append(callArgs, p.exprWithStringHint(id, bi == 0))
						} else {
							callArgs = append(callArgs, p.regOrParam(argOrder[k], bi == 0))
						}
					}
				}
				fmt.Fprintf(sb, "    v_ret = %s(%s); // call #%d\n", callee, strings.Join(callArgs, ", "), callIdx)
				clear(pendingRegVals)
				callIdx++
			}
		}
		flushSuppressed()

		// Compute union of registers actually live in any successor of bb.
		var succLive uint16
		for _, sid := range bb.Successors() {
			if sid >= 0 && sid < len(liveIn) {
				succLive |= liveIn[sid]
			}
		}
		if bb.Term == TermIndirect {
			// On partial/indirect exit keep RAX live so AI/analysts see partial return computation.
			succLive |= 1 << x86.RAX
		}

		// Emit ONLY live state updates for non-return blocks (loop variables / live cross-block values).
		if bb.Term != TermRet {
			for r := 0; r < numRegs; r++ {
				if (succLive & (1 << uint(r))) == 0 {
					continue
				}
				id := bb.OutRegs[r]
				if id == ExprInvalid || r == x86.RSP {
					continue
				}
				if fn.Arena != nil {
					e := fn.Arena.Get(id)
					if e.Op == ERegIn && e.Aux == uint8(r) && e.Width == p.wb {
						continue
					}
					// Skip uncollapsed noisy VM scratch expressions exceeding readable complexity
					// when it's not RAX/RCX/RDX (keep a compact comment instead of 4KB wall of MBA).
					if fn.Arena.NodeCount(id) > 120 && r != x86.RAX {
						fmt.Fprintf(sb, "    %s = /* complex VM expr (%d nodes) */;\n", p.regOrParam(uint8(r), false), fn.Arena.NodeCount(id))
						continue
					}
				}
				fmt.Fprintf(sb, "    %s = %s;\n", p.regOrParam(uint8(r), false), p.exprWithStringHint(id, bi == 0))
			}
		}

		// Terminator.
		nextBB := -1
		if bi+1 < len(fn.Blocks) && fn.Blocks[bi+1] != nil {
			nextBB = fn.Blocks[bi+1].ID
		}
		switch bb.Term {
		case TermRet:
			retExpr := bb.OutRegs[x86.RAX]
			if retExpr != ExprInvalid {
				fmt.Fprintf(sb, "    return %s;\n", p.expr(retExpr, bi == 0))
			} else if hasCalls {
				sb.WriteString("    return v_ret;\n")
			} else {
				sb.WriteString("    return 0;\n")
			}
		case TermJmp:
			if bb.TrueBB != nextBB {
				fmt.Fprintf(sb, "    goto loc_%d;\n", bb.TrueBB)
			}
		case TermBr:
			condStr := p.expr(bb.Cond, bi == 0)
			if bb.FalseBB == nextBB {
				fmt.Fprintf(sb, "    if (%s)\n        goto loc_%d;\n", condStr, bb.TrueBB)
			} else if bb.TrueBB == nextBB {
				fmt.Fprintf(sb, "    if (!(%s))\n        goto loc_%d;\n", condStr, bb.FalseBB)
			} else {
				fmt.Fprintf(sb, "    if (%s)\n        goto loc_%d;\n    else\n        goto loc_%d;\n",
					condStr, bb.TrueBB, bb.FalseBB)
			}
		case TermIndirect:
			if bb.Cond != ExprInvalid {
				fmt.Fprintf(sb, "    // indirect jump -> ((void(*)())(%s))();\n", p.expr(bb.Cond, bi == 0))
			} else {
				sb.WriteString("    // <partial trace stopped here>\n")
			}
			if bb.OutRegs[x86.RAX] != ExprInvalid {
				fmt.Fprintf(sb, "    return %s;\n", p.expr(bb.OutRegs[x86.RAX], bi == 0))
			}
		}
	}

	sb.WriteString("}\n")
}

// collectSummaryArtifacts gathers unique called API/function names and referenced
// printable strings across all lifted blocks for AI/analyst quick scanning.
func (p *pseudoCtx) collectSummaryArtifacts() (apis []string, strs []string) {
	apiSet := make(map[string]bool)
	strSet := make(map[string]bool)
	seenExpr := make(map[ExprID]bool)

	var scanExpr func(id ExprID, d int)
	scanExpr = func(id ExprID, d int) {
		if id == ExprInvalid || seenExpr[id] || d > 24 || p.fn.Arena == nil {
			return
		}
		seenExpr[id] = true
		e := p.fn.Arena.Get(id)
		if e.Op == EConst && p.img != nil && p.img.InImage(e.Imm) {
			if lit, ok := readPrintableString(p.img, e.Imm); ok && !strSet[lit] && len(strs) < 12 {
				strSet[lit] = true
				strs = append(strs, fmt.Sprintf("%q", lit))
			}
			return
		}
		scanExpr(e.A, d+1)
		scanExpr(e.B, d+1)
		scanExpr(e.C, d+1)
	}

	for _, bb := range p.fn.Blocks {
		if bb == nil {
			continue
		}
		for _, st := range bb.Stmts {
			if st.Kind == StmtCall {
				name := p.formatCallee(st)
				if !strings.HasPrefix(name, "(") && !apiSet[name] && len(apis) < 16 {
					apiSet[name] = true
					apis = append(apis, name)
				}
			}
			scanExpr(st.Addr, 0)
			scanExpr(st.Val, 0)
		}
		for _, id := range bb.OutRegs {
			scanExpr(id, 0)
		}
	}
	return apis, strs
}

// FormatIDAPythonScript generates an IDAPython helper script (`_ida_apply.py`)
// that applies VMPStatic's devirtualized C pseudocode as function comments at every
// recovered VA, adds `vmp_mut_`/`vmp_virt_` tags, and creates named bookmarks in IDA
// for any `.decmpl` recompiled shadow functions!
func FormatIDAPythonScript(funcs []*CompiledFunc, img *pe.Image, stubNames map[uint64]string, shadowSecRVA uint32, shadowOffsets map[uint32]uint32) string {
	var sb strings.Builder
	iatMap := buildIATMap(img)
	for va, name := range stubNames {
		if _, exists := iatMap[va]; !exists {
			iatMap[va] = name
		}
	}

	sb.WriteString("# VMPStatic v2.0 — IDAPython Annotation & Decompiled Shadow Script\n")
	sb.WriteString("# Usage in IDA Pro: File -> Script file... -> select this .py\n")
	sb.WriteString("import idaapi, idc, ida_funcs, ida_name\n\n")
	sb.WriteString("def apply_vmpstatic():\n")
	sb.WriteString("    applied = 0\n")

	for _, cf := range funcs {
		if cf == nil || cf.IR == nil {
			continue
		}
		fn := cf.IR
		origVA := img.ImageBase + uint64(fn.EntryRVA)
		var fbuf strings.Builder
		formatFuncPseudocode(&fbuf, fn, img, iatMap)
		pseudo := fbuf.String()
		if len(pseudo) > 3500 {
			pseudo = pseudo[:3500] + "\n// ... (see full _devirt.c for complete listing)\n"
		}
		// Escape as Python triple-quoted string safely.
		esc := strings.ReplaceAll(pseudo, `\`, `\\`)
		esc = strings.ReplaceAll(esc, `"""`, `\"\"\"`)

		status := "PARTIAL"
		if fn.Complete {
			status = "COMPLETE"
		}
		if cf.Patched {
			status = "PATCHED"
		}
		fmt.Fprintf(&sb, "    # %s [%s] %s\n", fmt.Sprintf("0x%X", origVA), fn.Kind.String(), status)
		fmt.Fprintf(&sb, "    idc.set_func_cmt(0x%X, \"\"\"%s\"\"\", 1)\n", origVA, esc)
		if shOff, ok := shadowOffsets[fn.EntryRVA]; ok && shadowSecRVA != 0 {
			shVA := img.ImageBase + uint64(shadowSecRVA+shOff)
			shName := fmt.Sprintf("vmpstatic_%s_%X", strings.ToLower(fn.Kind.String()), origVA)
			fmt.Fprintf(&sb, "    ida_funcs.add_func(0x%X)\n", shVA)
			fmt.Fprintf(&sb, "    ida_name.set_name(0x%X, %q, ida_name.SN_FORCE)\n", shVA, shName)
			fmt.Fprintf(&sb, "    idc.set_func_cmt(0x%X, \"Recompiled analysis shadow for sub_%X (press F5 in IDA!)\", 1)\n", shVA, origVA)
		}
		sb.WriteString("    applied += 1\n")
	}

	sb.WriteString("    print(f'[VMPStatic] Applied {applied} devirtualized comments / .decmpl shadow functions.')\n\n")
	sb.WriteString("apply_vmpstatic()\n")
	return sb.String()
}

// isInternalStackSpill returns true if addr is a concrete synthetic stack address
// inside VMPStatic's internal scratch stack (e.g. local register save/restore).
func (p *pseudoCtx) isInternalStackSpill(addr ExprID) bool {
	if p.fn.Arena == nil || addr == ExprInvalid {
		return false
	}
	v, ok := p.fn.Arena.IsConst(addr)
	if !ok {
		return false
	}
	if p.is64 {
		return v >= execStackBase64 && v < execStackBase64+execStackSize
	}
	return v >= execStackBase32 && v < execStackBase32+execStackSize
}

// computeBlockLiveRegs runs standard backward liveness dataflow over fn.Blocks
// returning a 16-bit GPR live-in mask per block ID.
func computeBlockLiveRegs(fn *IRFunc) []uint16 {
	n := len(fn.Blocks)
	liveIn := make([]uint16, n)
	liveOut := make([]uint16, n)
	useMask := make([]uint16, n)
	defMask := make([]uint16, n)

	collectUses := func(id ExprID) uint16 {
		if id == ExprInvalid || fn.Arena == nil {
			return 0
		}
		var mask uint16
		seen := make(map[ExprID]bool, 16)
		var walk func(cur ExprID, d int)
		walk = func(cur ExprID, d int) {
			if cur == ExprInvalid || seen[cur] || d > 40 {
				return
			}
			seen[cur] = true
			e := fn.Arena.Get(cur)
			if e.Op == ERegIn && e.Aux < 16 {
				mask |= 1 << e.Aux
				return
			}
			walk(e.A, d+1)
			walk(e.B, d+1)
			walk(e.C, d+1)
		}
		walk(id, 0)
		return mask
	}

	numRegs := fn.NumRegs()
	for i, bb := range fn.Blocks {
		if bb == nil {
			continue
		}
		var u, d uint16
		for _, st := range bb.Stmts {
			u |= collectUses(st.Addr) | collectUses(st.Val)
			if st.Kind == StmtCall {
				// Standard Win64 call consumes RCX/RDX/R8/R9 if not overwritten by prior StmtAssign.
				if fn.Is64 {
					u |= (1 << x86.RCX) | (1 << x86.RDX) | (1 << x86.R8) | (1 << x86.R9)
				}
			}
		}
		u |= collectUses(bb.Cond)
		if bb.Term == TermRet {
			u |= collectUses(bb.OutRegs[x86.RAX])
			if bb.OutRegs[x86.RAX] == ExprInvalid {
				u |= 1 << x86.RAX
			}
		} else {
			for r := 0; r < numRegs; r++ {
				if bb.OutRegs[r] != ExprInvalid {
					e := fn.Arena.Get(bb.OutRegs[r])
					if !(e.Op == ERegIn && e.Aux == uint8(r)) {
						d |= 1 << uint(r)
						u |= collectUses(bb.OutRegs[r])
					}
				}
			}
		}
		useMask[i] = u
		defMask[i] = d
		liveIn[i] = u
	}

	for iter := 0; iter < n+8; iter++ {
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
			in := useMask[i] | (out &^ defMask[i])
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

func (p *pseudoCtx) inferParams() []string {
	usedRegs := make(map[uint8]bool)
	usedStack := make(map[int64]bool)
	seen := make(map[ExprID]bool)
	var walk func(id ExprID, depth int)
	walk = func(id ExprID, depth int) {
		if id == ExprInvalid || seen[id] || depth > 48 || p.fn.Arena == nil {
			return
		}
		seen[id] = true
		e := p.fn.Arena.Get(id)
		switch e.Op {
		case ERegIn:
			usedRegs[e.Aux] = true
		case EStackIn:
			usedStack[int64(e.Imm)] = true
		default:
			walk(e.A, depth+1)
			walk(e.B, depth+1)
			walk(e.C, depth+1)
		}
	}
	if len(p.fn.Blocks) > 0 && p.fn.Blocks[0] != nil {
		b0 := p.fn.Blocks[0]
		for _, st := range b0.Stmts {
			walk(st.Addr, 0)
			walk(st.Val, 0)
		}
		for _, id := range b0.OutRegs {
			walk(id, 0)
		}
		walk(b0.Cond, 0)
	}

	var params []string
	if p.is64 {
		argRegs := []struct {
			r    uint8
			name string
		}{
			{x86.RCX, "a1"}, {x86.RDX, "a2"}, {x86.R8, "a3"}, {x86.R9, "a4"},
		}
		maxIdx := -1
		for i, ar := range argRegs {
			if usedRegs[ar.r] {
				maxIdx = i
			}
		}
		for i := 0; i <= maxIdx; i++ {
			params = append(params, "int64_t "+argRegs[i].name)
		}
		var offs []int64
		for off := range usedStack {
			if off >= 0x28 && off <= 0x60 && (off-0x28)%8 == 0 {
				offs = append(offs, off)
			}
		}
		sort.Slice(offs, func(i, j int) bool { return offs[i] < offs[j] })
		for _, off := range offs {
			params = append(params, "int64_t "+p.stackArg[off])
		}
	} else {
		maxArg := int64(0)
		for off := range usedStack {
			if off >= 4 && off <= 32 && off%4 == 0 && off/4 > maxArg {
				maxArg = off / 4
			}
		}
		for i := int64(1); i <= maxArg; i++ {
			params = append(params, fmt.Sprintf("int32_t a%d", i))
		}
	}
	if len(params) == 0 {
		return []string{"void"}
	}
	return params
}

func (p *pseudoCtx) regOrParam(r uint8, useParams bool) string {
	if useParams {
		if name, ok := p.argMap[r]; ok {
			return name
		}
	}
	return RegName(r, p.wb)
}

func (p *pseudoCtx) formatCallee(st IRStmt) string {
	if st.TargetVA != 0 {
		if api, ok := p.iatMap[st.TargetVA]; ok {
			return cleanAPIName(api)
		}
		if p.img != nil && p.img.InImage(st.TargetVA) {
			return fmt.Sprintf("sub_%X", st.TargetVA)
		}
		return fmt.Sprintf("((void *(*)())0x%X)", st.TargetVA)
	}
	if st.Addr != ExprInvalid && p.fn.Arena != nil {
		ae := p.fn.Arena.Get(st.Addr)
		if ae.Op == EConst {
			if api, ok := p.iatMap[ae.Imm]; ok {
				return cleanAPIName(api)
			}
			return fmt.Sprintf("(*(void *(**)())0x%X)", ae.Imm)
		}
		return fmt.Sprintf("(*(void *(**)())(%s))", p.expr(st.Addr, false))
	}
	if st.Val != ExprInvalid {
		return fmt.Sprintf("((void *(*)())(%s))", p.expr(st.Val, false))
	}
	return "unknown_fn"
}

func cleanAPIName(full string) string {
	if idx := strings.IndexByte(full, '!'); idx >= 0 {
		name := full[idx+1:]
		if strings.HasPrefix(name, "#") {
			dll := strings.TrimSuffix(strings.ToLower(full[:idx]), ".dll")
			return fmt.Sprintf("%s_ord_%s", dll, name[1:])
		}
		return name
	}
	return full
}

func (p *pseudoCtx) exprWithStringHint(id ExprID, useParams bool) string {
	s := p.expr(id, useParams)
	if p.fn.Arena != nil && p.img != nil {
		if v, ok := p.fn.Arena.IsConst(id); ok && p.img.InImage(v) {
			if lit, ok2 := readPrintableString(p.img, v); ok2 {
				return fmt.Sprintf("%s /* %q */", s, lit)
			}
		}
	}
	return s
}

func readPrintableString(img *pe.Image, va uint64) (string, bool) {
	if img == nil || !img.InImage(va) {
		return "", false
	}
	rva := uint32(va - img.ImageBase)
	sec := img.SectionOfRVA(rva)
	if sec < 0 || (img.Sections[sec].Characteristics&pe.SCN_MEM_EXECUTE) != 0 {
		return "", false
	}
	b, ok := img.ReadBytesRVA(rva, 64)
	if !ok || len(b) < 4 {
		return "", false
	}
	// Check ASCII
	n := 0
	for n < len(b) && b[n] >= 0x20 && b[n] < 0x7F {
		n++
	}
	if n >= 4 && (n < len(b) && b[n] == 0) {
		return string(b[:n]), true
	}
	// Check UTF-16LE
	var u []byte
	for i := 0; i+1 < len(b); i += 2 {
		if b[i] == 0 && b[i+1] == 0 {
			break
		}
		if b[i] >= 0x20 && b[i] < 0x7F && b[i+1] == 0 {
			u = append(u, b[i])
		} else {
			return "", false
		}
	}
	if len(u) >= 4 {
		return "L" + string(u), true
	}
	return "", false
}

func (p *pseudoCtx) expr(id ExprID, useParams bool) string {
	// Tight budget (220 nodes / depth 14) keeps C pseudocode concise, readable, and prevents
	// exponential formatting blowup on unrolled PRNG/table loops (like 624-step mt19937 init)!
	budget := 220
	return p.exprDepth(id, useParams, 0, &budget)
}

func (p *pseudoCtx) exprDepth(id ExprID, useParams bool, depth int, budget *int) string {
	if id == ExprInvalid || p.fn.Arena == nil {
		return "0"
	}
	if depth > 14 || *budget <= 0 {
		return "/*...*/"
	}
	*budget--
	e := p.fn.Arena.Get(id)
	switch e.Op {
	case EConst:
		if e.Imm < 10 {
			return fmt.Sprintf("%d", e.Imm)
		}
		if p.img != nil && p.img.InImage(e.Imm) {
			if api, ok := p.iatMap[e.Imm]; ok {
				return "&" + cleanAPIName(api)
			}
			if lit, ok := readPrintableString(p.img, e.Imm); ok {
				return fmt.Sprintf("%q", lit)
			}
		}
		return fmt.Sprintf("0x%X", e.Imm)
	case ERegIn:
		if useParams {
			if name, ok := p.argMap[e.Aux]; ok {
				if e.Width < p.wb {
					return fmt.Sprintf("(%s)%s", cTypeForWidth(e.Width, p.wb), name)
				}
				return name
			}
		}
		return RegName(e.Aux, e.Width)
	case EStackIn:
		off := int64(e.Imm)
		if name, ok := p.stackArg[off]; ok {
			return name
		}
		if off >= 0 {
			return fmt.Sprintf("*(%s *)(sp + 0x%X)", cTypeForWidth(e.Width, p.wb), off)
		}
		return fmt.Sprintf("*(%s *)(sp - 0x%X)", cTypeForWidth(e.Width, p.wb), -off)
	case ECallRet:
		if e.Aux == x86.RAX {
			return "v_ret"
		}
		return fmt.Sprintf("call%d_%s", e.Imm, RegName(e.Aux, e.Width))
	case ENot:
		return fmt.Sprintf("~(%s)", p.exprDepth(e.A, useParams, depth+1, budget))
	case ENeg:
		return fmt.Sprintf("-(%s)", p.exprDepth(e.A, useParams, depth+1, budget))
	case EZExt:
		return fmt.Sprintf("(%s)(%s)", cTypeForWidth(e.Width, p.wb), p.exprDepth(e.A, useParams, depth+1, budget))
	case ESExt:
		return fmt.Sprintf("(%s)(%s)", cSignedTypeForWidth(e.Width, p.wb), p.exprDepth(e.A, useParams, depth+1, budget))
	case ETrunc:
		return fmt.Sprintf("(%s)(%s)", cTypeForWidth(e.Width, p.wb), p.exprDepth(e.A, useParams, depth+1, budget))
	case ELoad:
		addr := p.exprDepth(e.A, useParams, depth+1, budget)
		if sn := SegName(e.Aux); sn != "" {
			if sn == "gs" && e.A != ExprInvalid {
				if cv, ok := p.fn.Arena.IsConst(e.A); ok {
					switch cv {
					case 0x30:
						return "NtCurrentTeb()"
					case 0x60:
						return "NtCurrentPeb()"
					}
				}
			}
			return fmt.Sprintf("__read%sqword(%s)", sn, addr)
		}
		return fmt.Sprintf("*(%s *)(%s)", cTypeForWidth(e.Width, p.wb), addr)
	case ESelect:
		return fmt.Sprintf("(%s ? %s : %s)",
			p.exprDepth(e.A, useParams, depth+1, budget),
			p.exprDepth(e.B, useParams, depth+1, budget),
			p.exprDepth(e.C, useParams, depth+1, budget))
	case ECmp:
		return fmt.Sprintf("(%s %s %s)",
			p.exprDepth(e.A, useParams, depth+1, budget),
			cCmpOp(e.Aux),
			p.exprDepth(e.B, useParams, depth+1, budget))
	case EAdd:
		if cv, ok := p.fn.Arena.IsConst(e.B); ok {
			neg := (-cv) & MaskFor(e.Width)
			if neg > 0 && neg <= 0x100000 {
				if neg < 10 {
					return fmt.Sprintf("(%s - %d)", p.exprDepth(e.A, useParams, depth+1, budget), neg)
				}
				return fmt.Sprintf("(%s - 0x%X)", p.exprDepth(e.A, useParams, depth+1, budget), neg)
			}
		}
		return fmt.Sprintf("(%s + %s)", p.exprDepth(e.A, useParams, depth+1, budget), p.exprDepth(e.B, useParams, depth+1, budget))
	case ERol:
		return fmt.Sprintf("_rotl%d(%s, %s)", e.Width, p.exprDepth(e.A, useParams, depth+1, budget), p.exprDepth(e.B, useParams, depth+1, budget))
	case ERor:
		return fmt.Sprintf("_rotr%d(%s, %s)", e.Width, p.exprDepth(e.A, useParams, depth+1, budget), p.exprDepth(e.B, useParams, depth+1, budget))
	default:
		opStr := e.Op.String()
		switch e.Op {
		case EIMul:
			opStr = "*"
		case EUDiv, ESDiv:
			opStr = "/"
		case EShr, ESar:
			opStr = ">>"
		}
		return fmt.Sprintf("(%s %s %s)",
			p.exprDepth(e.A, useParams, depth+1, budget),
			opStr,
			p.exprDepth(e.B, useParams, depth+1, budget))
	}
}

func cTypeForWidth(w, def uint8) string {
	if w == 0 {
		w = def
	}
	switch w {
	case 8:
		return "uint8_t"
	case 16:
		return "uint16_t"
	case 32:
		return "uint32_t"
	default:
		return "uint64_t"
	}
}

func cSignedTypeForWidth(w, def uint8) string {
	if w == 0 {
		w = def
	}
	switch w {
	case 8:
		return "int8_t"
	case 16:
		return "int16_t"
	case 32:
		return "int32_t"
	default:
		return "int64_t"
	}
}

func cCmpOp(cc uint8) string {
	switch cc & 0xF {
	case 0:
		return "/*OF*/!="
	case 1:
		return "/*!OF*/=="
	case 2:
		return "<"
	case 3:
		return ">="
	case 4:
		return "=="
	case 5:
		return "!="
	case 6:
		return "<="
	case 7:
		return ">"
	case 8:
		return "< 0 /*SF*/ ||"
	case 9:
		return ">= 0 /*NSF*/ &&"
	case 12:
		return "<"
	case 13:
		return ">="
	case 14:
		return "<="
	case 15:
		return ">"
	default:
		return "=="
	}
}
