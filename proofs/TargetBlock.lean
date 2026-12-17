import TargetMass

namespace TargetBlock
open TargetEncoding TargetBlend TargetMass

-- The class axis is fixed before folding. Work with the original lists of
-- class IDs, including duplicates, rather than assuming normalized inputs.
abbrev Labels := List Nat
def bit (c y : Nat) : Rat := if c = y then 1 else 0
def freq (ys : Labels) (c : Nat) := (ys.count c : Rat) / ys.length
def pair (group train : Labels) (c : Nat) := (freq group c, freq train c)
def active (axis train : Labels) := axis.filter fun c => decide (c ∈ train)

variable {axis train group ys : Labels} {c : Nat}

theorem bit_sum (ys : Labels) (c : Nat) :
    (ys.map (bit c)).sum = (ys.count c : Rat) := by
  induction ys with
  | nil => simp
  | cons y ys ih =>
    rw [List.map_cons, List.sum_cons, ih, List.count_cons, Rat.natCast_add]
    by_cases eq : c = y <;> simp [bit, eq, Ne.symm, Rat.add_zero, Rat.zero_add] <;> grind

theorem bit_mean (ys : Labels) (c : Nat) :
    (moments (ys.map (bit c))).data.1 = freq ys c := by
  simp [moments, freq, bit_sum]

private theorem bits (ys : Labels) (c : Nat) : Indicators (ys.map (bit c)) := by
  intro x hx
  obtain ⟨y, _, rfl⟩ := List.mem_map.mp hx
  unfold bit
  split <;> simp

private theorem positive (pop : ys ≠ []) : 0 < (ys.length : Rat) :=
  Rat.natCast_pos.mpr (List.length_pos_iff.mpr pop)

theorem frequency (pop : ys ≠ []) (c : Nat) :
    0 ≤ freq ys c ∧ freq ys c ≤ 1 ∧
      (freq ys c = 0 ↔ c ∉ ys) ∧ (freq ys c = 1 ↔ ∀ y ∈ ys, c = y) := by
  have b := indicator_scatter (bits ys c) (by simpa using pop)
  rw [bit_mean] at b
  have nz := Rat.ne_of_gt (positive pop)
  have eq : freq ys c * ys.length = (ys.count c : Rat) := Rat.div_mul_cancel nz
  refine ⟨b.1, b.2.1, ?_, ?_⟩
  · rw [← List.count_eq_zero]
    constructor
    · intro h
      rw [h, Rat.zero_mul] at eq
      simpa using eq.symm
    · intro h
      simp [freq, h, Rat.div_def]
  · rw [← List.count_eq_length]
    constructor
    · intro h
      rw [h, Rat.one_mul] at eq
      exact Rat.natCast_inj.mp eq.symm
    · intro h
      rw [freq, h, Rat.div_def, Rat.mul_inv_cancel _ nz]

-- Sum class counts by rows: each row adds one on exactly one axis.
theorem class_total (unique : axis.Nodup) (covers : ys ⊆ axis) :
    (axis.map (fun c => (ys.count c : Rat))).sum = (ys.length : Rat) := by
  induction ys with
  | nil =>
    clear covers unique
    induction axis <;> simp_all [Rat.zero_add]
  | cons y ys ih =>
    have add (cs : Labels) :
        (cs.map (fun c => ((y :: ys).count c : Rat))).sum =
        (cs.map (fun c => (ys.count c : Rat))).sum + (cs.map (bit y)).sum := by
      induction cs with
      | nil => simp [Rat.add_zero]
      | cons c cs step =>
        simp only [List.map_cons, List.sum_cons, step]
        rw [List.count_cons, Rat.natCast_add, bit]
        simp only [beq_iff_eq]
        split <;> simp only [Rat.natCast_ofNat] <;> grind
    rw [add, bit_sum, unique.count, ite_eq_left (covers List.mem_cons_self),
      ih (fun _ h => covers (List.mem_cons_of_mem _ h)), List.length_cons, Rat.natCast_add]

theorem prior_mass (unique : axis.Nodup) (covers : ys ⊆ axis) (pop : ys ≠ []) :
    (axis.map (freq ys)).sum = 1 := by
  have count (cs : Labels) :
      (cs.map (freq ys)).sum * ys.length = (cs.map (fun c => (ys.count c : Rat))).sum := by
    induction cs with
    | nil => simp
    | cons c cs ih =>
      rw [List.map_cons, List.sum_cons, Rat.add_mul, ih, List.map_cons, List.sum_cons,
        freq, Rat.div_mul_cancel (Rat.ne_of_gt (positive pop))]
  have h := (count axis).trans (class_total unique covers)
  have := Rat.mul_inv_cancel _ (Rat.ne_of_gt (positive pop))
  grind

theorem block_inputs (unique : axis.Nodup) (covers : train ⊆ axis)
    (sub : group ⊆ train) (pop : group ≠ []) :
    Valid (axis.map (pair group train)) ∧ unit (axis.map (pair group train)) := by
  have rows : train ≠ [] := by
    obtain ⟨y, hy⟩ := List.exists_mem_of_ne_nil group pop
    exact List.ne_nil_of_mem (sub hy)
  refine ⟨?_, ?_⟩
  · intro z hz
    obtain ⟨c, _, rfl⟩ := List.mem_map.mp hz
    have g := frequency pop c
    have p := frequency rows c
    exact ⟨g.1, p.1, fun h => g.2.2.1.mpr (fun hc => p.2.2.1.mp h (sub hc))⟩
  · simp only [unit, List.map_map]
    exact ⟨prior_mass unique (fun _ h => covers (sub h)) pop, prior_mass unique covers rows⟩

theorem support_size (axis group : Labels) (rows : train ≠ []) :
    (support (axis.map (pair group train))).length = (active axis train).length := by
  have same (c : Nat) : 0 < freq train c ↔ c ∈ train := by
    have := frequency rows c
    grind
  simp [support, active, List.filter_map, Function.comp_def, pair, same]

theorem pure_iff (covers : group ⊆ axis) (pop : group ≠ []) (train : Labels) :
    Pure (axis.map (pair group train)) ↔ ∃ c, ∀ y ∈ group, c = y := by
  constructor
  · intro h
    obtain ⟨c, hc⟩ := List.exists_mem_of_ne_nil group pop
    have one := h _ (List.mem_map_of_mem (f := pair group train) (covers hc))
    have b := frequency pop c
    exact ⟨c, b.2.2.2.mp (one.resolve_left (fun eq => b.2.2.1.mp eq hc))⟩
  · rintro ⟨c, only⟩ z hz
    obtain ⟨y, _, rfl⟩ := List.mem_map.mp hz
    have b := frequency pop y
    by_cases hy : y ∈ group
    · exact .inr (b.2.2.2.mpr (fun k hk => (only y hy).symm.trans (only k hk)))
    · exact .inl (b.2.2.1.mpr hy)

theorem matched_iff (pop : group ≠ []) (rows : train ≠ []) (axis : Labels) :
    Matched (axis.map (pair group train)) ↔
      ∀ c ∈ axis, group.count c * train.length = train.count c * group.length := by
  have eq (c : Nat) : freq group c = freq train c ↔
      group.count c * train.length = train.count c * group.length := by
    have a : freq group c * group.length = (group.count c : Rat) :=
      Rat.div_mul_cancel (Rat.ne_of_gt (positive pop))
    have b : freq train c * train.length = (train.count c : Rat) :=
      Rat.div_mul_cancel (Rat.ne_of_gt (positive rows))
    have := Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.mul_pos (positive pop) (positive rows)))
    rw [← Rat.natCast_inj, Rat.natCast_mul, Rat.natCast_mul, ← a, ← b]
    grind
  simp [Matched, pair, eq]

-- Use the same moment callback for training complements and full fits.
def estimate (smooth : Option Rat) (g p : Summary (Rat × Rat)) :=
  let z := (g.data.1, p.data.1)
  match smooth with
  | some s => blend g.n s z
  | none =>
    if p.data.2 = 0 then p.data.1
    else blend (p.data.2 / p.n) (g.data.2 / g.n / g.n) z

def fitted (smooth : Option Rat) (group train : Labels) (c : Nat) :=
  estimate smooth (moments (group.map (bit c))) (moments (train.map (bit c)))

theorem adaptive_column (pop : group ≠ []) (rows : train ≠ []) (c : Nat) :
    fitted none group train c = adaptive group.length (pair group train c) := by
  have h := indicator_blend (bits group c) (bits train c)
    (by simpa using pop) (by simpa using rows)
  simp only [fitted, estimate, bit_mean, pair]
  simpa only [moments, List.length_map, bit_sum, freq] using h

theorem fixed_column (group train : Labels) (s : Rat) (c : Nat) :
    fitted (some s) group train c = blend group.length s (pair group train c) := by
  simp only [fitted, estimate, bit_mean, pair]
  simp [moments]

def block (axis group train : Labels) (known : Bool) (smooth : Option Rat) :=
  if known && group.length != 0 then axis.map (fitted smooth group train)
  else axis.map (freq train)

def UnitCase (axis group train : Labels) (known : Bool) (smooth : Option Rat) :=
  known = false ∨ group = [] ∨ smooth ≠ none ∨ (active axis train).length ≤ 2 ∨
    (∃ c, ∀ y ∈ group, c = y) ∨
    ∀ c ∈ axis, group.count c * train.length = train.count c * group.length

theorem fitted_mass (unique : axis.Nodup) (covers : train ⊆ axis)
    (sub : group ⊆ train) (rows : train ≠ []) (known : Bool) (smooth : Option Rat)
    (valid : ∀ s, smooth = some s → 0 ≤ s) :
    let mass := (block axis group train known smooth).sum
    mass ≤ 1 ∧ (mass = 1 ↔ UnitCase axis group train known smooth) := by
  simp only [block, UnitCase]
  split
  next used =>
    have pop : group ≠ [] := by simp at used; exact used.2
    have hit : known = true := (Bool.and_eq_true _ _).mp used |>.1
    have hn := positive pop
    obtain ⟨ok, norm⟩ := block_inputs unique covers sub pop
    cases smooth with
    | some s =>
      have h := fixed_mass norm hn (valid s rfl)
      have eq : axis.map (fitted (some s) group train) =
          (axis.map (pair group train)).map (blend group.length s) := by
        rw [List.map_map]
        exact List.map_congr_left fun c _ => fixed_column group train s c
      rw [eq, h]
      simp
    | none =>
      have h := adaptive_mass hn ok norm
      have eq : axis.map (fitted none group train) =
          (axis.map (pair group train)).map (adaptive group.length) := by
        rw [List.map_map]
        exact List.map_congr_left fun c _ => adaptive_column pop rows c
      rw [support_size _ _ rows, pure_iff (fun _ h => covers (sub h)) pop train,
        matched_iff pop rows axis] at h
      simpa [eq, hit, pop] using h
  next miss =>
    rw [prior_mass unique covers rows]
    simp at miss
    cases known <;> simp_all

-- The held block consists of actual successful fold callbacks in class
-- order. Even if a class is seen only in the held fold, it keeps its slot.
theorem cross_fitted_mass (fold key y : Nat → Nat) (n i : Nat) (order : List Nat)
    (sorted : Sorted fold order) (perm : order.Perm (List.range n)) (inside : i < n)
    (other : ∃ j < n, fold j ≠ fold i) (unique : axis.Nodup)
    (covers : ∀ j < n, y j ∈ axis) (known : Bool) (smooth : Option Rat)
    (valid : ∀ s, smooth = some s → 0 ≤ s) :
    let train := (List.range n).filter fun j => fold j != fold i
    let group := train.filter fun j => key j == key i
    let callbacks := axis.map fun c =>
      encode exactStats fold key i order (bit c ∘ y) known (fun s => s.data.1) (estimate smooth)
    ∃ values : List Rat, callbacks = values.map some ∧ values.sum ≤ 1 ∧
      (values.sum = 1 ↔ UnitCase axis (group.map y) (train.map y) known smooth) := by
  intro train group callbacks
  obtain ⟨j, hj, ne⟩ := other
  have present : j ∈ train := by simp [train, hj, ne]
  have rows : train.map y ≠ [] := List.ne_nil_of_mem (List.mem_map_of_mem present)
  have all : train.map y ⊆ axis := by
    intro c hc
    obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hc
    exact covers k (List.mem_range.mp (List.mem_filter.mp hk).1)
  have sub : group.map y ⊆ train.map y := by
    intro c hc
    obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hc
    exact List.mem_map_of_mem (List.mem_filter.mp hk).1
  refine ⟨_, ?_, fitted_mass unique all sub rows known smooth valid⟩
  unfold callbacks block
  rw [List.length_map]
  split <;> rw [List.map_map] <;> apply List.map_congr_left <;> intro c _
  all_goals
    rw [encoding_refit fold key n i order sorted perm inside]
    change some (if known && group.length != 0 then
        estimate smooth (moments (group.map (bit c ∘ y))) (moments (train.map (bit c ∘ y)))
      else (moments (train.map (bit c ∘ y))).data.1) = _
    rw [← List.map_map, ← List.map_map]
    simp only [Function.comp_apply, fitted, bit_mean]
    split <;> first | rfl | contradiction

end TargetBlock
