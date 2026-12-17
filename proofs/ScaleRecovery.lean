import TargetUnits
import BranchLayout

namespace ScaleRecovery

open TargetUnits (Scale encode decode)

-- A missing reading is a value, distinct from failure to recover a field.
-- Model finite statistics as rationals. A missing required statistic
-- erases a dense column; zero divisors are unusable and may instead cause
-- a numerical error. All round trips below assume successful arithmetic.
abbrev Reading := Option Rat
abbrev Units := {s : Scale // s.divisor ≠ 0}

def select (center divisor : Reading) (shift resize : Bool) : Option Units := do
  let m ← if shift then center else some 0
  let d ← if resize then divisor else some 1
  if h : d = 0 then none else some ⟨⟨m, d⟩, h⟩

theorem active_units (center divisor : Reading) (shift resize : Bool) :
    (select center divisor shift resize).isSome ↔
      (shift → center.isSome) ∧ (resize → divisor.isSome ∧ divisor ≠ some 0) := by
  cases shift <;> cases resize <;> cases center <;> cases divisor <;>
    simp [select, show (1 : Rat) ≠ 0 by decide] <;> split <;> simp_all

-- Range, max-absolute and interquartile scaling replace small measured
-- spans by one. A reported one cannot distinguish a fallback from a unit span.
def safe (ε span : Rat) := if span < ε then 1 else span

theorem positive_divisor {ε : Rat} (positive : 0 < ε) (span : Rat) :
    0 < safe ε span ∧ (safe ε span = 1 ↔ span < ε ∨ span = 1) := by
  have : (0 : Rat) < 1 := by decide
  unfold safe
  split <;> grind

theorem fallback_units {ε : Rat} (positive : 0 < ε) (m span : Rat) :
    (select (some m) (some (safe ε span)) true true).isSome := by
  have := (positive_divisor positive span).1
  rw [active_units]
  simp
  grind

-- MinMax stores a multiplier, not the divisor used by the other scalers.
theorem reciprocal_range (m span x z : Rat) :
    (x - m) * (1 / span) = encode ⟨m, span⟩ x ∧
    z / (1 / span) + m = decode ⟨m, span⟩ z := by
  simp [encode, decode, Rat.div_def, Rat.one_mul, Rat.inv_inv]

def forward (fit : Option Units) (x : Reading) : Reading :=
  fit.bind fun s => x.map (encode s.val)

def recover (fit : Option Units) (z : Reading) : Option Reading :=
  fit.map fun s => z.map (decode s.val)

theorem recovered (fit : Option Units) (x : Reading) :
    recover fit (forward fit x) = if fit.isSome then some x else none := by
  cases fit with
  | none => rfl
  | some s =>
    cases x with
    | none => rfl
    | some x =>
      have back := TargetUnits.target_round_trip s.property [x]
      simpa [recover, forward] using back

theorem known_gap (fit : Option Units) :
    recover fit (forward fit none) = some none ↔ fit.isSome := by
  cases fit <;> simp [recovered]

theorem same_image (fit : Option Units) (x y : Reading) :
    forward fit x = forward fit y ↔ fit = none ∨ x = y := by
  constructor
  · intro h
    have eq := congrArg (recover fit) h
    rw [recovered, recovered] at eq
    cases fit <;> simp_all
  · rintro (rfl | rfl) <;> rfl

-- In sparse scale-only mode an implicit zero bypasses the arithmetic.
-- An explicitly stored zero takes the dense path, even for an empty fit.
theorem stored_zero (d : Reading) :
    forward (select none d false true) (some 0) = some 0 ↔ d.isSome ∧ d ≠ some 0 := by
  cases d with
  | none => simp [forward, select]
  | some d =>
    by_cases h : d = 0 <;> simp [forward, select, h, encode, Rat.div_def, Rat.sub_self]

variable {I : Type}

def row (fits : I → Option Units) (ids : List I) (x : I → Reading) :=
  ids.map fun i => forward (fits i) (x i)

variable {fits : I → Option Units} {ids : List I} {x : I → Reading} {j : Nat} {i : I}

-- Source counts are a separate check. Here each occurrence of the
-- same field has the same units, as in one fitted scaler branch.
theorem row_collision (fits : I → Option Units) (ids : List I) (x y : I → Reading) :
    row fits ids x = row fits ids y ↔ ∀ i ∈ ids, fits i = none ∨ x i = y i := by
  simp only [row, List.map_eq_map_iff, same_image]

theorem alternative [DecidableEq I] (hit : i ∈ ids) :
    (∃ y, row fits ids x = row fits ids y ∧ x i ≠ y i) ↔ fits i = none := by
  constructor
  · rintro ⟨y, same, ne⟩
    exact ((row_collision _ _ _ _).mp same i hit).resolve_right ne
  · intro lost
    let other : Reading := if (x i).isSome then none else some 0
    let y := fun k => if k = i then other else x k
    refine ⟨y, (row_collision _ _ _ _).mpr ?_, ?_⟩
    · intro k _
      by_cases eq : k = i
      · exact .inl (eq ▸ lost)
      · simp [y, eq]
    · cases h : x i <;> simp [y, other, h]

theorem forced_reading [DecidableEq I] (hit : i ∈ ids) (v : Reading) :
    recover (fits i) (forward (fits i) (x i)) = some v ↔
      ∀ y, row fits ids x = row fits ids y → y i = v := by
  rw [recovered]
  constructor
  · intro answer y same
    rcases (row_collision _ _ _ _).mp same i hit with lost | eq
    · simp [lost] at answer
    · split at answer <;> grind
  · intro unique
    have actual := unique x rfl
    have good : fits i ≠ none := by
      intro bad
      obtain ⟨y, same, changed⟩ := (alternative (fits := fits) (x := x) hit).mpr bad
      exact changed (actual.trans (unique y same).symm)
    simp [Option.isSome_iff_ne_none, good, actual]

open BranchLayout

-- The fitted widths locate the scaled values, even when a preceding
-- branch emits no columns. Scatter the answer to the selected source.
theorem recovered_slice {ws : List Nat} {blocks : Blocks Reading} {b : Nat}
    (layout : widths blocks = ws) (found : blocks[b]? = some (row fits ids x))
    (hit : ids[j]? = some i) :
    ((portion ws b blocks.flatten)[j]?.bind (recover (fits i))) =
      if (fits i).isSome then some (x i) else none := by
  rw [fitted_slice layout found, row, List.getElem?_map, hit]
  exact recovered _ _

-- Definedness of the observed standardizer's mean and unnormalized
-- scatter. Counts are per feature; the sparse restart flag is global.
-- Assume finite initial moments for nonempty batches and no overflow.
structure Moments where
  count : Nat
  mean : Bool
  scatter : Bool

def fresh (n : Nat) : Moments := ⟨n, decide (0 < n), decide (0 < n)⟩

def update (a : Moments) (b : Nat) (csr reset : Bool) : Moments :=
  if csr && reset then fresh b
  else if b = 0 then ⟨a.count, a.mean, csr && a.scatter⟩
  else if a.count = 0 then ⟨b, false, !csr⟩
  else ⟨a.count + b, a.mean, a.mean && a.scatter⟩

theorem dense_second (a b : Nat) :
    update (fresh a) b false false = ⟨a + b, decide (0 < a), decide (0 < b)⟩ := by
  cases a <;> cases b <;> simp [update, fresh]

theorem sparse_second (a b : Nat) (reset : Bool) (whole : reset → a = 0) :
    update (fresh a) b true reset =
      ⟨a + b, decide (0 < if reset then b else a), decide (0 < if reset then b else a)⟩ := by
  cases reset
  · cases a <;> cases b <;> simp [update, fresh]
  · simp [update, fresh, whole rfl]

-- A scale-only second dense fit can use a finite nonzero new divisor
-- even though a centered transform cannot recover the same field.
theorem independent_units {b : Nat} (seen : 0 < b) {d : Rat} (positive : d ≠ 0)
    (m : Rat) (x : Reading) :
    let stats := update (fresh 0) b false false
    let fit := fun shift => select (if stats.mean then some m else none)
      (if stats.scatter then some d else none) shift true
    recover (fit false) (forward (fit false) x) = some x ∧
    recover (fit true) (forward (fit true) x) = none := by
  simp [dense_second, seen, recovered, select, positive]

-- The old mean participates in the correction whenever both counts
-- are positive. One more nonempty batch cannot rescue a missing scatter.
theorem next_scatter (a b c : Nat) (old : 0 < a+b) (new : 0 < c) (csr : Bool) :
    (update (update (fresh a) b false false) c csr false).scatter ↔ 0 < a ∧ 0 < b := by
  rw [dense_second]
  simp [update, show ¬(a = 0 ∧ b = 0) by omega, Nat.ne_of_gt new]

end ScaleRecovery
