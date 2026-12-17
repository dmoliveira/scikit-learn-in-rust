import Bounded

namespace EpochClock

-- An epoch visits the training indices, not the held-out portion. The
-- optimizer advances once per nonempty chunk, including a short tail.
def updates (n w : Nat) := (n + (w - 1)) / w

theorem step_index {w : Nat} (width : 0 < w) (n i : Nat) :
    i < updates n w ↔ i * w < n := by
  rw [updates, Nat.lt_div_iff_mul_lt width, Nat.add_sub_cancel]

theorem batch_count {A : Type} {w : Nat} (width : 0 < w) (ids : List A) :
    (Bounded.batches w ids).length = updates ids.length w := by
  have same (i : Nat) : (Bounded.batches w ids).length ≤ i ↔ updates ids.length w ≤ i := by
    rw [← List.getElem?_eq_none_iff, Bounded.batch_at width]
    have := step_index width ids.length i
    split <;> simp <;> omega
  exact Nat.le_antisymm ((same _).mpr (Nat.le_refl _)) ((same _).mp (Nat.le_refl _))

theorem step_bounds {n w : Nat} (rows : 0 < n) (width : 0 < w) :
    0 < updates n w ∧ updates n w ≤ n := by
  have noMore := step_index width n n
  have := Nat.le_mul_of_pos_right n width
  exact ⟨(step_index width n 0).mpr (by simpa), by omega⟩

structure Epoch where
  rows : Nat
  width : Nat
  refit : Bool
  nonempty : 0 < rows
  positive : 0 < width

structure Clock where
  samples : Nat
  steps : Nat
  epochs : Nat

def initial : Clock := ⟨0, 0, 0⟩
def advance (c : Clock) (e : Epoch) : Clock :=
  ⟨c.samples + e.rows, (if e.refit then 0 else c.steps) + updates e.rows e.width,
    c.epochs + 1⟩

def Valid (c : Clock) := c.epochs ≤ c.samples ∧ c.steps ≤ c.samples

-- Refit resets the solver, never the sample count. With changing widths
-- or row sets there is no single divisor for the whole history.
theorem advance_valid {c : Clock} (ok : Valid c) (e : Epoch) :
    Valid (advance c e) ∧ 0 < (advance c e).steps := by
  have := step_bounds e.nonempty e.positive
  simp only [Valid, advance] at *
  split <;> omega

theorem history_valid (history : List Epoch) :
    Valid (history.foldl advance initial) ∧
      (history.foldl advance initial).epochs = history.length := by
  have run (xs : List Epoch) (c : Clock) (ok : Valid c) :
      Valid (xs.foldl advance c) ∧ (xs.foldl advance c).epochs = c.epochs + xs.length := by
    induction xs generalizing c with
    | nil => exact ⟨ok, rfl⟩
    | cons e rest ih =>
      obtain ⟨valid, count⟩ := ih _ (advance_valid ok e).1
      refine ⟨valid, ?_⟩
      rw [List.foldl_cons, count, List.length_cons]
      simp only [advance]
      omega
  simpa [initial] using run history initial (by simp [initial, Valid])

-- Necessary bounds when the saved permutation gives the last training
-- size. They also apply to an unshuffled *first* epoch, whose size is
-- known directly from the sample counter.
def accepts (c : Clock) (n w : Nat) :=
  0 < n ∧ n ≤ c.samples - (c.epochs - 1) ∧ (c.epochs = 1 → n = c.samples) ∧
    updates n w ≤ c.steps ∧ c.steps ≤ c.samples - n + updates n w

theorem saved_bounds (history : List Epoch) (last : Epoch) :
    accepts ((history ++ [last]).foldl advance initial) last.rows last.width := by
  obtain ⟨⟨epochs, steps⟩, count⟩ := history_valid history
  have start : (history.foldl advance initial).epochs = 0 →
      (history.foldl advance initial).samples = 0 := by
    intro zero
    have : history = [] := List.length_eq_zero_iff.mp (by omega)
    simp [this, initial]
  have := last.nonempty
  simp only [accepts, List.foldl_append, List.foldl_cons, List.foldl_nil, advance]
  split <;> omega

theorem first_epoch (e : Epoch) :
    (advance initial e).steps = updates (advance initial e).samples e.width := by
  simp [advance, initial]

-- Both bounds can be attained. Starting with a fresh optimizer reaches
-- the lower end; carrying an optimizer that took singleton steps reaches
-- the upper end. No reconstruction of the original steps is implied.
theorem tight_bounds (c : Clock) (last : Epoch) :
    (advance c { last with refit := true }).steps = updates last.rows last.width ∧
    (c.steps = c.samples →
      (advance c { last with refit := false }).steps = c.samples + updates last.rows last.width) := by
  simp [advance]

-- The checked addition before training protects each step, even when
-- usize addition of the raw range start and width would have overflowed.
theorem checked_epoch {c : Clock} (ok : Valid c) (e : Epoch) (limit i : Nat)
    (fits : c.samples + e.rows ≤ limit) (live : i < updates e.rows e.width) :
    (if e.refit then 0 else c.steps) + i + 1 ≤ limit ∧
    let start := i * e.width
    let stop := min (min (start + e.width) limit) e.rows
    (Bounded.batches e.width (List.range e.rows))[i]? =
      some (List.range' start (stop - start)) ∧ start < stop ∧ stop ≤ e.rows := by
  have bounds := step_bounds e.nonempty e.positive
  have part := Bounded.batch_range e.positive limit e.rows i (by omega)
    ((step_index e.positive _ _).mp live)
  exact ⟨by unfold Valid at ok; split <;> omega, part.1, part.2.1, part.2.2.1⟩

-- A continuing call appends only the new losses, even when it stops
-- early. Iterations for this call depend on the native prefix length.
theorem new_epochs {A : Type} (before added : List A) :
    (before ++ added).length - before.length = added.length ∧
    (before ++ added).drop before.length = added := by
  simp

end EpochClock
