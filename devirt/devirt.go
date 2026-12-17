package devirt

import (
	"fmt"
	"runtime"
	"sort"
	"sync"

	"github.com/notsnakesilent/VMPStatic/pe"
)

// CompiledFunc holds the lifted IR, recompiled native machine code, equivalence
// self-check status, and PE patch metadata for a single candidate function.
type CompiledFunc struct {
	IR        *IRFunc
	Code      []byte
	Verified  bool // passed 5-input randomized concrete equivalence check
	VerifyMsg string
	DevirtRVA uint32
	Patched   bool
}

// Options configures the static devirtualizer pipeline.
type Options struct {
	EnablePatch bool              // emit .devirt section & patch verified functions
	FilterRVAs  []uint32          // optional specific function RVAs to target
	Workers     int               // parallel goroutines (default runtime.NumCPU())
	Verbose     bool
	StubNames   map[uint64]string // optional WinEnv StubVA -> "dll!api" map for pseudocode/IR reports
	// Optional live progress callback invoked as each candidate finishes (done, total, verified, patched, lastRVA, kind).
	OnProgress func(done, total, verified, patched int, rva uint32, kind FuncKind)
}

// Result summarizes a devirt.Run execution over a PE image.
type Result struct {
	Discovered     int
	Lifted         int
	Complete       int
	Verified       int
	Patched        int
	DevirtSecRVA   uint32
	Funcs          []*CompiledFunc
	ReportText     string
	PseudocodeText string
}

// Run executes the full parallel static devirtualization pipeline:
//   1. Discover virtualized, mutated, and ultra-protected candidate functions.
//   2. Lift CFG + optimize SSA IR in parallel with a shared thread-safe LUTCache.
//   3. Compile each complete IRFunc to native x64/x86 machine code.
//   4. Verify each compiled function with the 5-input randomized equivalence self-check.
//   5. If opts.EnablePatch is set, append a `.devirt` section and patch verified
//      function entries in `.text` with `E9 rel32 -> .devirt`.
//   6. Format the lifted VMIL & disassembly report.
func Run(img *pe.Image, vmpInfo pe.VMPSectionInfo, opts Options) (*Result, error) {
	if img == nil {
		return nil, fmt.Errorf("devirt.Run: nil PE image")
	}

	cands := Discover(img, vmpInfo, opts.FilterRVAs)
	if len(opts.FilterRVAs) > 0 && len(cands) == 0 {
		cands = filterCandidates(img, vmpInfo, cands, opts.FilterRVAs)
	}

	res := &Result{
		Discovered: len(cands),
	}
	if len(cands) == 0 {
		res.ReportText = FormatReport(nil, img)
		return res, nil
	}

	workers := opts.Workers
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	if workers > len(cands) {
		workers = len(cands)
	}
	if workers < 1 {
		workers = 1
	}

	// Shared read-only memory snapshot for parallel lifting & equivalence verification
	// before any in-place patching mutates img.Mem.
	origMem := make([]byte, len(img.Mem))
	copy(origMem, img.Mem)

	cache := NewLUTCache()
	compiled := make([]*CompiledFunc, len(cands))

	type job struct {
		idx  int
		cand CandidateFunc
	}
	jobs := make(chan job, len(cands))
	for i, c := range cands {
		jobs <- job{idx: i, cand: c}
	}
	close(jobs)

	var wg sync.WaitGroup
	var progMu sync.Mutex
	var doneCount, verCount int
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				cf := processCandidate(img, origMem, vmpInfo, j.cand, cache, opts.Verbose)
				compiled[j.idx] = cf
				if opts.OnProgress != nil {
					progMu.Lock()
					doneCount++
					if cf != nil && cf.Verified {
						verCount++
					}
					d, v := doneCount, verCount
					progMu.Unlock()
					opts.OnProgress(d, len(cands), v, 0, j.cand.EntryRVA, j.cand.Kind)
				}
			}
		}()
	}
	wg.Wait()

	// Collect results in deterministic RVA order.
	sort.Slice(compiled, func(i, j int) bool {
		return compiled[i].IR.EntryRVA < compiled[j].IR.EntryRVA
	})

	irFuncs := make([]*IRFunc, 0, len(compiled))
	for _, cf := range compiled {
		if cf == nil || cf.IR == nil {
			continue
		}
		res.Funcs = append(res.Funcs, cf)
		irFuncs = append(irFuncs, cf.IR)
		if len(cf.IR.Blocks) > 0 {
			res.Lifted++
		}
		if cf.IR.Complete {
			res.Complete++
		}
		if cf.Verified {
			res.Verified++
		}
	}

	// Patch verified functions into a new `.devirt` section when requested.
	if opts.EnablePatch && res.Verified > 0 {
		secRVA, patchedCount, err := patchImageWithDevirt(img, res.Funcs, opts.Verbose)
		if err != nil {
			return res, fmt.Errorf("devirt.Run: patch .devirt: %w", err)
		}
		res.DevirtSecRVA = secRVA
		res.Patched = patchedCount
	}

	res.ReportText = FormatReport(irFuncs, img)
	res.PseudocodeText = FormatPseudocode(irFuncs, img, opts.StubNames)
	return res, nil
}

func filterCandidates(img *pe.Image, vmpInfo pe.VMPSectionInfo, cands []CandidateFunc, filterRVAs []uint32) []CandidateFunc {
	want := make(map[uint32]bool, len(filterRVAs))
	for _, rva := range filterRVAs {
		want[rva] = true
	}
	found := make(map[uint32]bool, len(filterRVAs))
	var out []CandidateFunc
	for _, c := range cands {
		if want[c.EntryRVA] {
			out = append(out, c)
			found[c.EntryRVA] = true
		}
	}
	// If user explicitly asked for an RVA that Discover didn't pick up automatically,
	// synthesize a CandidateFunc so it can still be attempted.
	for _, rva := range filterRVAs {
		if found[rva] {
			continue
		}
		out = append(out, CandidateFunc{
			EntryRVA: rva,
			Kind:     KindVirt,
			Name:     fmt.Sprintf("sub_%x", img.ImageBase+uint64(rva)),
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].EntryRVA < out[j].EntryRVA })
	return out
}

func processCandidate(img *pe.Image, origMem []byte, vmpInfo pe.VMPSectionInfo, cand CandidateFunc, cache *LUTCache, verbose bool) *CompiledFunc {
	cf := &CompiledFunc{}
	fn, err := LiftFunctionWithVMP(img, vmpInfo, cand, cache)
	if err != nil || fn == nil {
		if fn == nil {
			fn = &IRFunc{
				EntryRVA: cand.EntryRVA,
				Kind:     cand.Kind,
				Is64:     img.Is64,
				Arena:    NewExprArena(),
			}
		}
		if err != nil {
			fn.MarkIncomplete(err.Error())
		} else {
			fn.MarkIncomplete("lift returned nil IRFunc")
		}
		cf.IR = fn
		cf.VerifyMsg = "skipped: " + fn.Diag
		return cf
	}

	Optimize(fn)
	cf.IR = fn

	if !fn.Complete {
		cf.VerifyMsg = "incomplete IR: " + fn.Diag
		return cf
	}

	// Provisional baseVA for codegen & verification (using an unused VA past SizeOfImage).
	// When patching into `.devirt`, functions containing absolute/RIP-relative references
	// are recompiled at their exact final DevirtRVA!
	provisionalVA := img.ImageBase + uint64(alignUp32(img.SizeOfImage, img.SectionAlign))
	var code []byte
	if fn.Is64 {
		code, err = CompileX64(fn, provisionalVA)
	} else {
		code, err = CompileX86(fn, provisionalVA)
	}
	if err != nil {
		cf.VerifyMsg = fmt.Sprintf("codegen failed: %v", err)
		return cf
	}
	cf.Code = code

	// 5-input randomized equivalence self-check before ever allowing a patch!
	ok, msg := verifyEquivalence(img, origMem, fn, code, provisionalVA)
	cf.Verified = ok
	cf.VerifyMsg = msg
	if verbose {
		fmt.Printf("[devirt] RVA 0x%x (%s): complete=%v code=%dB verified=%v (%s)\n",
			fn.EntryRVA, fn.Kind, fn.Complete, len(code), ok, msg)
	}
	return cf
}
