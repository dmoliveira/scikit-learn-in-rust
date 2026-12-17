import Selection

namespace ValidationRecord

-- Represent the order (including ties) of finite computed scores by
-- integers. none as the initial score is the negative-infinity sentinel.
-- No earlier layers are candidates: a missing copy means the live layers
-- keep changing through the final epoch of the new call.
variable {A : Type}

structure Record (α : Type) where
  best : Option Int
  saved : Option α

def beats (old : Option Int) (score : Int) : Bool :=
  old.all (· < score)

def visit (score : A → Int) (state : Record A) (x : A) : Record A :=
  if beats state.best (score x) then ⟨some (score x), some x⟩ else state

def scan (score : A → Int) (past : List Int) (epochs : List A) :=
  epochs.foldl (visit score) ⟨past.max?, none⟩

theorem strict_record (past : List Int) (s : Int) :
    beats past.max? s ↔ ∀ v ∈ past, v < s := by
  cases e : past.max? with
  | none => simp [beats, List.max?_eq_none_iff.mp e]
  | some best =>
    obtain ⟨mem, top⟩ := List.max?_eq_some_iff.mp e
    simp only [beats, Option.all_some, decide_eq_true_eq]
    exact ⟨fun better v hv => Int.lt_of_le_of_lt (top v hv) better, fun all => all best mem⟩

-- Continuing the comparison requires the historical maximum but no
-- historical layer copy, even if tolerance or patience has changed.
theorem replay_best (score : A → Int) (past : List Int) (epochs : List A) :
    (scan score past epochs).best = (past ++ epochs.map score).max? := by
  suffices back : ∀ xs : List A,
      (scan score past xs.reverse).best = (past ++ xs.reverse.map score).max? by
    simpa using back epochs.reverse
  intro epochs
  induction epochs with
  | nil => simp [scan]
  | cons x xs ih =>
    have step : scan score past (xs.reverse ++ [x]) = visit score (scan score past xs.reverse) x := by
      simp [scan]
    rw [List.reverse_cons, step, visit, ih, List.map_append, List.map_singleton, ← List.append_assoc]
    generalize past ++ xs.reverse.map score = vs at ih ⊢
    split
    · rename_i improves
      have bound := (strict_record ..).mp improves
      exact (List.max?_eq_some_iff.mpr ⟨by simp, by grind⟩).symm
    · rename_i no
      rw [ih]
      cases eq : vs.max? with
      | none => simp [List.max?_eq_none_iff.mp eq, beats] at no
      | some b =>
        obtain ⟨mem, top⟩ := List.max?_eq_some_iff.mp eq
        simp [beats, eq] at no
        symm
        exact List.max?_eq_some_iff.mpr ⟨by simp [mem], by grind⟩

theorem restart (score : A → Int) (past : List Int) (xs ys : List A) :
    ys.foldl (visit score) ⟨(scan score past xs).best, none⟩ =
      scan score (past ++ xs.map score) ys := by
  rw [replay_best, scan]

private theorem two_steps (score : A → Int) (old : Option Int) (x y : A) :
    visit score (visit score ⟨old, none⟩ x) y =
      visit score ⟨old, none⟩ (if score x < score y then y else x) := by
  cases old with
  | none => simp [visit, beats]; split <;> rfl
  | some v =>
    by_cases a : v < score x <;> by_cases b : score x < score y <;>
      simp [visit, beats, a, b] <;> grind

-- Reduce a complete call to one comparison against the *first* best
-- epoch of this call. Tolerance can change the supplied list's length,
-- but never which layers win on that list.
theorem one_comparison (score : A → Int) (past : List Int) (x : A) (xs : List A) :
    scan score past (x :: xs) =
      visit score ⟨past.max?, none⟩ (Selection.winner score x xs) := by
  induction xs generalizing x with
  | nil => rfl
  | cons y ys ih =>
    rw [scan, List.foldl_cons, List.foldl_cons, two_steps]
    exact ih _

theorem saved_iff (score : A → Int) (past : List Int) (x : A) (xs : List A) :
    (scan score past (x :: xs)).saved.isSome ↔
      ∃ y ∈ x :: xs, ∀ v ∈ past, v < score y := by
  rw [one_comparison, visit]
  obtain ⟨left, right, order, earlier, later⟩ := Selection.first_best score x xs
  split
  · rename_i beatsOld
    exact iff_of_true rfl ⟨_, by rw [order]; simp, (strict_record ..).mp beatsOld⟩
  · rename_i no
    refine iff_of_false (by simp) ?_
    rintro ⟨y, mem, improves⟩
    apply no
    rw [strict_record]
    rw [order] at mem
    intro v hv
    have := improves v hv
    grind

def selectEpoch (past : List Int) (score : Nat → Int) (n : Nat) : Nat :=
  (scan score past (List.range n)).saved.getD (n-1)

theorem refit_epoch (past : List Int) (score : Nat → Int) {n : Nat} (ran : 0 < n) :
    let best := Selection.bestIndex score n
    selectEpoch past score n = if past.all (· < score best) then best else n-1 := by
  have order : List.range n = 0 :: List.range' 1 (n-1) := by
    cases n with
    | zero => omega
    | succ n => rw [List.range_eq_range']; rfl
  have compare (s : Int) : beats past.max? s = past.all (· < s) :=
    Bool.eq_iff_iff.mpr (by simp [strict_record, List.all_eq_true])
  rw [selectEpoch, order, one_comparison, visit, compare]
  simp only [Selection.bestIndex]
  split <;> split <;> first | rfl | contradiction

theorem fresh_epoch (score : Nat → Int) {n : Nat} (ran : 0 < n) :
    selectEpoch [] score n = Selection.bestIndex score n := by
  rw [refit_epoch _ _ ran]
  simp

theorem refit_choice (past : List Int) (score : Nat → Int) {n : Nat} (ran : 0 < n) :
    let picked := selectEpoch past score n
    picked < n ∧
      ((∀ v ∈ past, v < score picked) ∧
        (∀ i < picked, score i < score picked) ∧ (∀ i < n, score i ≤ score picked) ∨
       picked = n-1 ∧ ∃ v ∈ past, ∀ i < n, score i ≤ v) := by
  obtain ⟨bound, top⟩ := Selection.best_index score n ran
  rw [refit_epoch _ _ ran]
  simp only [List.all_eq_true, decide_eq_true_eq]
  split
  · rename_i better
    refine ⟨bound, .inl ⟨better, ?_, fun i hi => (top i hi).1⟩⟩
    intro i hi
    have := top i (by omega)
    have ne : score i ≠ score (Selection.bestIndex score n) :=
      fun e => Nat.not_le_of_lt hi (this.2 e)
    omega
  · rename_i no
    simp only [Classical.not_forall, Int.not_lt] at no
    obtain ⟨v, mem, hi⟩ := no
    exact ⟨by omega, .inr ⟨rfl, v, mem, fun i h => Int.le_trans (top i h).1 hi⟩⟩

-- A tied score at an earlier validation boundary is enough to force the
-- last update, even when a later saved score was strictly worse.
theorem old_record (past : List Int) (score : Nat → Int) {n : Nat} (ran : 0 < n)
    {v : Int} (mem : v ∈ past) (bound : ∀ i < n, score i ≤ v) :
    selectEpoch past score n = n-1 := by
  have := refit_choice past score ran
  rcases this.2 with better | last
  · have := Int.lt_irrefl v (Int.lt_of_lt_of_le (better.1 v mem) (bound _ this.1))
    contradiction
  · exact last.1

theorem changes_winner (past : List Int) (score : Nat → Int) {n : Nat} (ran : 0 < n) :
    selectEpoch past score n ≠ selectEpoch [] score n ↔
      Selection.bestIndex score n ≠ n-1 ∧ ∃ v ∈ past, ∀ i < n, score i ≤ v := by
  rw [fresh_epoch _ ran]
  constructor
  · intro changed
    rw [refit_epoch _ _ ran] at changed
    simp only [List.all_eq_true, decide_eq_true_eq] at changed
    split at changed
    · contradiction
    rename_i no
    simp only [Classical.not_forall, Int.not_lt] at no
    obtain ⟨v, mem, hi⟩ := no
    have best := Selection.best_index score n ran
    exact ⟨Ne.symm changed, v, mem, fun i h => Int.le_trans (best.2 i h).1 hi⟩
  · rintro ⟨distinct, v, mem, bound⟩
    rw [old_record past score ran mem bound]
    exact Ne.symm distinct

theorem perfect_tie (s : Int) {n : Nat} (ran : 0 < n) (past : List Int) (mem : s ∈ past) :
    selectEpoch [] (fun _ => s) n = 0 ∧ selectEpoch past (fun _ => s) n = n-1 := by
  rw [fresh_epoch _ ran]
  have first := Selection.best_index (fun _ => s) n ran
  exact ⟨Nat.eq_zero_of_le_zero ((first.2 0 ran).2 rfl), old_record _ _ ran mem (by simp)⟩

end ValidationRecord
