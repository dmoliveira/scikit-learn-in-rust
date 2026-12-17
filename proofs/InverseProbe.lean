import CallbackBuffers
import IndicatorRows

namespace InverseProbe

-- Python follows the reference slice. Rust promises at most 100 rows.
-- We work with a nonempty batch for both bounds and let the empty
-- schedule fall out of the definition for unvalidated Python calls.
def python (n : Nat) := max 1 (n / 100)
def native (n : Nat) := (n + 99) / 100
def count (n step : Nat) := if n = 0 then 0 else (n - 1) / step + 1
def positions (n step : Nat) := List.range' 0 (count n step) step

variable {n step : Nat}

theorem probe_index (positive : 0 < step) (i : Nat) :
    i < count n step ↔ step * i < n := by
  by_cases empty : n = 0
  · simp [count, empty]
  rw [count, ite_eq_right empty, Nat.lt_succ_iff, Nat.le_div_iff_mul_le positive, Nat.mul_comm i]
  omega

theorem sampled_row (positive : 0 < step) (i j : Nat) :
    (positions n step)[i]? = some j ↔ step * i < n ∧ step * i = j := by
  by_cases h : i < count n step
  · simp [positions, List.getElem?_range' h, (probe_index positive _).mp h]
  · rw [positions, List.getElem?_eq_none (by rw [List.length_range']; omega)]
    simp [← probe_index positive, h]

theorem probed (positive : 0 < step) (j : Nat) :
    j ∈ positions n step ↔ j < n ∧ step ∣ j := by
  simp only [positions, List.mem_range', Nat.zero_add, probe_index positive]
  constructor
  · rintro ⟨i, bound, rfl⟩
    exact ⟨bound, ⟨i, rfl⟩⟩
  · rintro ⟨bound, i, rfl⟩
    exact ⟨i, bound, rfl⟩

theorem ordered_probe (n : Nat) (positive : 0 < step) :
    (positions n step).Sublist (List.range n) :=
  Sparse.ordered_sublist (List.pairwise_lt_range' _ positive)
    (fun j h => ((probed positive j).mp h).1)

theorem fits_budget (positive : 0 < step) (budget : Nat) :
    (positions n step).length ≤ budget ↔ n ≤ step * budget := by
  rw [positions, List.length_range', ← Nat.not_lt, ← Nat.not_lt, probe_index positive]

theorem native_stride (nonempty : 0 < n) :
    0 < native n ∧ (positions n (native n)).length ≤ 100 ∧
      ∀ s, 0 < s → (positions n s).length ≤ 100 → native n ≤ s := by
  have pos : 0 < native n := by unfold native; omega
  refine ⟨pos, (fits_budget pos _).mpr (by unfold native; omega), ?_⟩
  intro s hs h
  rw [fits_budget hs] at h
  unfold native
  omega

theorem python_stride (n : Nat) :
    0 < python n ∧ (positions n (python n)).length ≤ 199 ∧
      (100 ≤ n → 100 ≤ (positions n (python n)).length) := by
  have pos : 0 < python n := by unfold python; omega
  refine ⟨pos, (fits_budget pos _).mpr (by unfold python; omega), ?_⟩
  intro h
  rw [positions, List.length_range']
  have : 99 < count n (python n) := (probe_index pos _).mpr (by unfold python; omega)
  omega

theorem sharp_bound : (positions 199 (python 199)).length = 199 ∧
    (positions 200 (python 200)).length = 100 := by
  simp only [positions, List.length_range']
  decide

theorem same_schedule (nonempty : 0 < n) :
    positions n (python n) = positions n (native n) ↔ n ≤ 100 ∨ 100 ∣ n := by
  have py := (python_stride n).1
  have rs := (native_stride nonempty).1
  have steps : python n = native n ↔ n ≤ 100 ∨ 100 ∣ n := by
    rw [Nat.dvd_iff_mod_eq_zero]
    unfold python native
    omega
  rw [← steps]
  refine ⟨fun same => ?_, fun h => by rw [h]⟩
  by_cases small : n ≤ 100
  · exact steps.mpr (.inl small)
  have second : (positions n (python n))[1]? = some (python n) :=
    (sampled_row py _ _).mpr (by unfold python; simp; omega)
  rw [same, sampled_row rs, Nat.mul_one] at second
  exact second.2.symm

-- The following detection statement assumes row-local behavior. In
-- particular, an arbitrary callback need not behave the same on a slice
-- and the whole batch. The predicate is the supplied comparison result.
def passes (n step : Nat) (ok : Nat → Bool) := (positions n step).all ok

theorem detects (positive : 0 < step) (ok : Nat → Bool) :
    passes n step ok = false ↔ ∃ i, i < n ∧ step ∣ i ∧ ok i = false := by
  simp [passes, List.all_eq_false, probed positive, and_assoc]

theorem complete_iff (positive : 0 < step) :
    (∀ ok, passes n step ok = true → ∀ i < n, ok i = true) ↔ n ≤ 1 ∨ step = 1 := by
  constructor
  · intro full
    by_cases small : n ≤ 1
    · exact .inl small
    have seen : 1 ∈ positions n step := by
      have h := full (fun i => decide (i ∈ positions n step)) (by simp [passes]) 1 (by omega)
      exact of_decide_eq_true h
    exact .inr (Nat.dvd_one.mp ((probed positive _).mp seen).2)
  · intro all ok accept i bound
    apply List.all_eq_true.mp accept
    apply (probed positive i).mpr
    rcases all with small | rfl
    · exact ⟨bound, by rw [show i = 0 by omega]; simp⟩
    · exact ⟨bound, by simp⟩

-- When a callback can edit its argument, comparing against a live view
-- preserves every possible baseline exactly when no sampled row is writable.
theorem baseline_safe (positive : 0 < step) (writes : List Nat) :
    (∀ before after : Nat → Bool, (∀ i, i ∉ writes → after i = before i) →
      (positions n step).map after = (positions n step).map before) ↔
    ∀ i < n, step ∣ i → i ∉ writes := by
  rw [CallbackBuffers.borrow_iff]
  simp only [probed positive, and_imp]

-- Compare rows of equal shape, never the common prefix or a broadcast.
-- Treat the per-cell tolerance test as opaque.
variable {A : Type}

def paired (ok : A → A → Bool) (xs ys : List A) :=
  xs.length == ys.length && (xs.zip ys).all (fun p => ok p.1 p.2)

theorem paired_cells (ok : A → A → Bool) (xs ys : List A) :
    paired ok xs ys = true ↔ xs.length = ys.length ∧
      ∀ i (hx : i < xs.length) (hy : i < ys.length), ok xs[i] ys[i] = true := by
  simp only [paired, Bool.and_eq_true, beq_iff_eq, List.all_eq_true]
  refine and_congr_right fun _ => ⟨?_, ?_⟩
  · intro check i hx hy
    have atPair : i < (xs.zip ys).length := by rw [List.length_zip]; omega
    simpa only [List.getElem_zip] using check _ (List.getElem_mem atPair)
  · intro cells p hp
    obtain ⟨i, h, rfl⟩ := List.mem_iff_getElem.mp hp
    rw [List.getElem_zip]
    exact cells i _ _

theorem same_shape (ok : A → A → Bool) (xs ys : List (List A)) :
    paired (paired ok) xs ys = true → xs.map List.length = ys.map List.length := by
  rw [paired_cells]
  rintro ⟨size, cells⟩
  apply List.ext_getElem (by simp [size])
  intro i hx hy
  rw [List.getElem_map, List.getElem_map]
  exact ((paired_cells _ _ _).mp (cells i _ _)).1

theorem gathered_check (ok : A → A → Bool) (before after : Nat → A) (positive : 0 < step) :
    let ids := positions n step
    paired ok (ids.map before) (ids.map after) = true ↔
      ∀ j < n, step ∣ j → ok (before j) (after j) = true := by
  simp [paired, List.zip_map', List.all_eq_true, probed positive]

-- Canonical entries after explicit zeros have been removed. CSR tests
-- the offsets and column IDs, then compares the two flat value arrays.
-- Restoring the row boundaries gives the same check including empty rows.
def keys (rows : List (List (Nat × A))) := rows.map (List.map Prod.fst)
def values (rows : List (List (Nat × A))) := rows.flatten.map Prod.snd

private theorem grouped (ok : A → A → Bool) (xs ys : List (List (Nat × A)))
    (aligned : keys xs = keys ys) :
    paired ok (values xs) (values ys) =
      paired (paired ok) (xs.map (List.map Prod.snd)) (ys.map (List.map Prod.snd)) := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all [keys, values, paired]
  | cons x xs ih =>
    cases ys with
    | nil => simp [keys] at aligned
    | cons y ys =>
      obtain ⟨head, rest⟩ := List.cons.inj aligned
      have size : x.length = y.length := by simpa using congrArg List.length head
      have tail : xs.length = ys.length := by simpa [keys] using congrArg List.length rest
      have flat : xs.flatten.length = ys.flatten.length := by
        have := congrArg (fun z => (z.map List.length).sum) rest
        simpa [List.length_flatten, Function.comp_def] using this
      have eq := ih ys rest
      simp only [values, paired, List.length_map, flat, tail, beq_self_eq_true, Bool.true_and] at eq
      have same : (x.map Prod.snd).length = (y.map Prod.snd).length := by simp [size]
      simp only [values, paired, List.flatten_cons, List.map_append, List.map_cons,
        List.length_cons, List.length_append, List.length_map, List.zip_append same,
        List.zip_cons_cons, List.all_cons, List.all_append, eq, size, flat, tail,
        beq_self_eq_true, Bool.true_and]

theorem sparse_check (ok : A → A → Bool) (xs ys : List (List (Nat × A))) :
    (IndicatorRows.pack (keys xs) = IndicatorRows.pack (keys ys) ∧
      paired ok (values xs) (values ys) = true) ↔
    keys xs = keys ys ∧
      paired (paired ok) (xs.map (List.map Prod.snd)) (ys.map (List.map Prod.snd)) = true := by
  rw [IndicatorRows.packed_identity]
  exact and_congr_right fun h => by rw [grouped ok xs ys h]

end InverseProbe
