import Std

namespace Continuation

-- The first finite loss sets the baseline. Early stopping takes at least
-- one positive patience interval after that. Extra adaptive-rate intervals
-- increase the delay; disabling early stopping just leaves the cap binding.
theorem epoch_limits (first last : Nat) :
    (0 < first ∧ first ≤ last ∧ ¬(first = 1 ∧ last > 1)) ↔
      (0 < last ∧ ∃ delay > 0, first = min (1 + delay) last) := by
  constructor
  · intro h
    exact ⟨by omega, max 1 (first - 1), by omega, by omega⟩
  · rintro ⟨_, delay, _, _⟩
    omega

-- continued_fit sorts clocks and checks consecutive pairs, without
-- enumerating possible epoch counts from the checkpoint.
def wholeEpochGaps (rows current : Nat) : List Nat → Prop
  | [] => True
  | next :: rest => rows ∣ next - current ∧ wholeEpochGaps rows next rest

private theorem gaps_from_first (rows low : Nat) (rest : List Nat)
    (sorted : (low :: rest).Pairwise (· ≤ ·)) :
    wholeEpochGaps rows low rest ↔ ∀ x ∈ low :: rest, rows ∣ x - low := by
  induction rest generalizing low with
  | nil => simp [wholeEpochGaps]
  | cons next rest ih =>
    obtain ⟨smallest, tail⟩ := List.pairwise_cons.mp sorted
    have le := smallest next List.mem_cons_self
    rw [wholeEpochGaps, ih next tail]
    constructor
    · rintro ⟨step, later⟩ x hx
      rcases List.mem_cons.mp hx with rfl | h
      · simp
      · have above : next ≤ x := by
          rcases List.mem_cons.mp h with rfl | hx
          · exact Nat.le_refl _
          · exact (List.pairwise_cons.mp tail).1 x hx
        rw [show x - low = (x - next) + (next - low) by omega]
        exact Nat.dvd_add (later x h) step
    · intro all
      have step := all next (by simp)
      refine ⟨step, fun x hx => ?_⟩
      rw [show x - next = (x - low) - (next - low) by omega]
      exact Nat.dvd_sub (all x (List.mem_cons_of_mem _ hx)) step

private theorem endpoints (low : Nat) (rest : List Nat)
    (sorted : (low :: rest).Pairwise (· ≤ ·)) :
    ∀ x ∈ low :: rest, low ≤ x ∧ x ≤ (low :: rest).getLast (by simp) := by
  induction rest generalizing low with
  | nil => simp
  | cons next rest ih =>
    obtain ⟨smallest, tail⟩ := List.pairwise_cons.mp sorted
    rw [List.getLast_cons_cons]
    intro x hx
    rcases List.mem_cons.mp hx with rfl | h
    · exact ⟨Nat.le_refl _, Nat.le_trans (smallest next List.mem_cons_self)
        (ih next tail next List.mem_cons_self).2⟩
    · exact ⟨smallest x h, (ih next tail x h).2⟩

-- Exactly the sample-count part of continued_fit. A witness is obtained
-- by assigning the smallest clock the earliest permitted epoch and
-- attributing its excess to a common, nonempty online suffix. The actual
-- training history need not be unique. Average counts are checked separately.
theorem sample_clock_history (rows earliest latest low : Nat) (rest : List Nat)
    (positive : 0 < rows) (limits : earliest ≤ latest)
    (sorted : (low :: rest).Pairwise (· ≤ ·)) :
    let high := (low :: rest).getLast (by simp)
    (rows * earliest < low ∧ high - low ≤ rows * (latest - earliest) ∧
      wholeEpochGaps rows low rest) ↔
    ∃ online > 0, ∀ x ∈ low :: rest,
      ∃ epochs, earliest ≤ epochs ∧ epochs ≤ latest ∧ x = rows * epochs + online := by
  intro high
  rw [gaps_from_first rows low rest sorted]
  constructor
  · rintro ⟨past, span, gaps⟩
    refine ⟨low - rows * earliest, by omega, fun x hx => ?_⟩
    obtain ⟨lo, hi⟩ := endpoints low rest sorted x hx
    obtain ⟨extra, diff⟩ := gaps x hx
    have bound : rows * extra ≤ rows * (latest - earliest) := by
      rw [← diff]
      exact Nat.le_trans (Nat.sub_le_sub_right hi _) span
    have := Nat.le_of_mul_le_mul_left bound positive
    exact ⟨earliest + extra, by omega, by omega, by rw [Nat.mul_add]; omega⟩
  · rintro ⟨online, positiveSuffix, history⟩
    obtain ⟨a, lower, _, first⟩ := history low List.mem_cons_self
    obtain ⟨b, _, upper, last⟩ := history high (List.getLast_mem _)
    have := Nat.mul_le_mul_left rows lower
    have := Nat.mul_le_mul_left rows upper
    refine ⟨by omega, by rw [Nat.mul_sub]; omega, fun x hx => ?_⟩
    obtain ⟨e, _, _, eq⟩ := history x hx
    rw [eq, first, Nat.add_sub_add_right]
    exact Nat.dvd_sub (Nat.dvd_mul_right _ _) (Nat.dvd_mul_right _ _)

-- PA-I skips zero-norm rows before advancing the solver's local counter.
-- At a call boundary the *public* sample count includes those rows.
-- The next call starts from that count, not from the local counter.
def tick (start : Nat) (state : Nat × Nat) (active : Bool) :=
  if active then (state.1 + 1, state.2 + if start ≤ state.1 + 1 then 1 else 0)
  else state

def averagedAfter (start seen averaged active : Nat) :=
  averaged + ((seen + active - (start - 1)) - (seen - (start - 1)))

theorem active_clock (start seen averaged : Nat) (flags : List Bool) :
    flags.foldl (tick start) (seen, averaged) =
      (seen + flags.count true, averagedAfter start seen averaged (flags.count true)) := by
  induction flags generalizing seen averaged with
  | nil => simp [averagedAfter]
  | cons used rest ih =>
    cases used
    · simpa [tick] using ih seen averaged
    · simp only [List.foldl_cons, tick, ite_true, ih, List.count_cons_self,
        Prod.mk.injEq, averagedAfter]
      split <;> omega

-- Each full-fit pair is (epochs, averaged). All classes train on the
-- same rows, so a single active-row count per epoch must explain them
-- all. If no average is visible, zero active rows is one possible witness.
def fullCounts (before : Nat) (states : List (Nat × Nat)) : Prop :=
  match states.find? (fun s => decide (0 < s.2)) with
  | none => True
  | some s =>
    let active := (s.2 + before) / s.1
    ∀ t ∈ states, t.2 = active * t.1 - before

theorem pa1_full_counts (rows before : Nat) (states : List (Nat × Nat))
    (valid : ∀ s ∈ states, 0 < s.1 ∧ s.2 ≤ rows * s.1 - before) :
    fullCounts before states ↔
      ∃ active ≤ rows, ∀ s ∈ states, s.2 = active * s.1 - before := by
  unfold fullCounts
  cases h : states.find? (fun s => decide (0 < s.2)) with
  | none =>
    have zero := List.find?_eq_none.mp h
    exact ⟨fun _ => ⟨0, Nat.zero_le _, fun s hs => by simpa using zero s hs⟩,
      fun _ => trivial⟩
  | some s =>
    have mem := List.mem_of_find?_eq_some h
    have positive : 0 < s.2 := by simpa using List.find?_some h
    obtain ⟨epochs, bound⟩ := valid s mem
    constructor
    · intro counts
      refine ⟨(s.2 + before) / s.1, Nat.div_le_of_le_mul ?_, counts⟩
      rw [Nat.mul_comm]
      omega
    · rintro ⟨active, _, counts⟩
      have := counts s mem
      have recover : (s.2 + before) / s.1 = active := by
        rw [show s.2 + before = active * s.1 by omega, Nat.mul_div_cancel _ epochs]
      simpa only [recover] using counts

-- Each call starts from (public sample count, iterates averaged). Only
-- the second component of the local counters survives the call.
def batchClock (start : Nat) (state : Nat × Nat) (flags : List Bool) :=
  (state.1 + flags.length, (flags.foldl (tick start) state).2)

def compatible (start : Nat) (left right : Nat × Nat) : Prop :=
  left.1 ≤ right.1 ∧
    left.2 ≤ left.1 - (start - 1) ∧ right.2 ≤ right.1 - (start - 1) ∧
    left.2 ≤ right.2 ∧ right.2 - left.2 ≤ right.1 - left.1

-- Two one-vs-rest solvers can stop after different epochs a and b.
-- Given a common active count per full epoch, the individual bounds and
-- adjacent average-gap test hold through any number of online batches.
-- By active_clock only the number of active flags matters within a call.
theorem pa1_clock_gap (start rows active a b : Nat) (batches : List (List Bool))
    (size : active ≤ rows) (ordered : a ≤ b) :
    let run := fun epochs =>
      batches.foldl (batchClock start) (rows * epochs, active * epochs - (start - 1))
    compatible start (run a) (run b) := by
  suffices scan : ∀ l r, compatible start l r →
      compatible start (batches.foldl (batchClock start) l) (batches.foldl (batchClock start) r) by
    apply scan
    have := Nat.mul_le_mul_right a size
    have := Nat.mul_le_mul_right b size
    have := Nat.mul_le_mul_left rows ordered
    have := Nat.mul_le_mul_left active ordered
    have gap := Nat.mul_le_mul_right (b - a) size
    rw [Nat.mul_sub, Nat.mul_sub] at gap
    dsimp only [compatible]
    omega
  induction batches with
  | nil => exact fun _ _ h => h
  | cons flags rest ih =>
    rintro ⟨x,u⟩ ⟨y,v⟩ valid
    apply ih
    have count : flags.count true ≤ flags.length := List.count_le_length
    simp only [compatible, batchClock, active_clock, averagedAfter] at valid ⊢
    omega

-- While non-PA-I averaging is paused, the visible slopes keep changing
-- but the standard and average intercepts used on resume stay frozen.
-- Treat a weight vector W and a bias B as opaque values. The two cases
-- distinguish which slope buffer is visible, even if both values agree.
inductive Buffers (W B : Type) where
  | standard (last : W × B) (deferred : Option (W × B))
  | average (last mean : W × B)

variable {W B : Type}

def visible : Buffers W B → W × B
  | .standard last _ => last
  | .average _ mean => mean

-- Reference model: keep both original models and write through to the
-- exposed slope vector after each successful call. The prediction bias
-- during the pause is separate from both frozen intercepts.
def writeVisible (s : Buffers W B) (w : W) : Buffers W B :=
  match s with
  | .standard last deferred => .standard (w, last.2) deferred
  | .average last mean => .average last (w, mean.2)

def writeThrough (s : (W × B) × Buffers W B) (step : W × B → Option (W × B)) :=
  match step s.1 with
  | none => s
  | some model => (model, writeVisible s.2 model.1)

-- Compact Saved::Standard / Saved::Average from optimizer/continuation.rs:
-- retain the other vector, if any, and the displaced scalar only.
inductive Saved (W B : Type) where
  | standard (intercept : B) (deferred : Option (W × B))
  | average (intercept : B) (last : W × B)

def save : Buffers W B → Saved W B
  | .standard last deferred => .standard last.2 deferred
  | .average last mean => .average mean.2 last

def resume (saved : Saved W B) (model : W × B) : Buffers W B :=
  match saved with
  | .standard b mean => .standard (model.1, b) mean
  | .average b last => .average last (model.1, b)

def pausedStep (model : W × B) (step : W × B → Option (W × B)) :=
  (step model).getD model

-- For an arbitrary sequence of successful and rejected paused calls,
-- reconstruct exactly the two buffers of the write-through model.
-- This includes a pause with an old average hidden behind a later start.
theorem paused_buffers (initial : Buffers W B) (steps : List (W × B → Option (W × B))) :
    let current := steps.foldl pausedStep (visible initial)
    steps.foldl writeThrough (visible initial, initial) = (current, resume (save initial) current) := by
  suffices run : ∀ (saved : Saved W B) (model : W × B),
      let final := steps.foldl pausedStep model
      steps.foldl writeThrough (model, resume saved model) = (final, resume saved final) by
    have h : resume (save initial) (visible initial) = initial := by cases initial <;> rfl
    simpa only [h] using run (save initial) (visible initial)
  induction steps with
  | nil => intros; rfl
  | cons step rest ih =>
    intro saved model
    cases h : step model with
    | none => simpa [writeThrough, pausedStep, h] using ih saved model
    | some next =>
      have change : writeVisible (resume saved model) next.1 = resume saved next := by
        cases saved <;> rfl
      simpa [writeThrough, pausedStep, h, change] using ih saved next

-- try_dense computes every class's change before the first commit.
-- A state can include its class label and the target for this row.
-- Zip with the original states only after all checks pass. A rejected
-- change yields no partial prefix to publish; the caller can then run
-- the general solver on the original states.
theorem staged_class_update {State Change : Type} (states : List State)
    (check : State → Option Change) (commit : State → Change → State) :
    let staged := (states.mapM check).map (List.zipWith commit states)
    staged = states.mapM (fun s => (check s).map (commit s)) ∧
      (staged = none ↔ ∃ s ∈ states, check s = none) := by
  induction states with
  | nil => simp
  | cons s rest ih =>
    obtain ⟨same, failed⟩ := ih
    cases h : check s with
    | none => simp [h]
    | some change =>
      cases tail : rest.mapM check <;>
        simp [h, tail, ← same] at failed ⊢ <;> grind

end Continuation
