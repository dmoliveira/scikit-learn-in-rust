import MemberOrder

namespace Bounded

-- Model try_map_bounded at a fixed sequence of per-index outcomes. Each
-- started batch is completely evaluated, but the merge is sequential and
-- can stop partway through it. No commutativity of updates is assumed.
variable {A E S : Type} {w : Nat}

def batches (w : Nat) (xs : List A) : List (List A) :=
  if 0 < w ∧ 0 < xs.length then xs.take w :: batches w (xs.drop w) else []
termination_by xs.length
decreasing_by simp; omega

theorem batch_order (positive : 0 < w) (xs : List A) :
    (batches w xs).flatten = xs := by
  rw [batches]
  split
  · rw [List.flatten_cons, batch_order positive (xs.drop w), List.take_append_drop]
  · have : xs.length = 0 := by omega
    simp [List.length_eq_zero_iff.mp this]
termination_by xs.length
decreasing_by simp; omega

theorem batch_at (positive : 0 < w) (xs : List A) (b : Nat) :
    (batches w xs)[b]? =
      if b * w < xs.length then some ((xs.drop (b * w)).take w) else none := by
  induction b generalizing xs with
  | zero =>
    rw [batches]
    by_cases nonempty : 0 < xs.length <;> simp [positive, nonempty]
  | succ b ih =>
    rw [batches, Nat.succ_mul]
    split
    · rw [List.getElem?_cons_succ, ih, List.drop_drop, Nat.add_comm w,
        List.length_drop]
      split <;> split <;> first | rfl | omega
    · rw [ite_eq_right (by omega)]
      simp

-- A representable exclusive end clamps saturating addition even if
-- start + width itself is larger than the machine maximum.
theorem batch_range (positive : 0 < w) (limit n b : Nat) (fits : n ≤ limit)
    (active : b * w < n) :
    let start := b * w
    let stop := min (min (start + w) limit) n
    (batches w (List.range n))[b]? = some (List.range' start (stop - start)) ∧
      start < stop ∧ stop ≤ n ∧ stop - start ≤ w ∧
      (stop - start < w → stop = n) := by
  intro start stop
  have span : min w (n - start) = stop - start := by unfold stop; omega
  refine ⟨?_, by unfold stop; omega⟩
  rw [batch_at positive, List.length_range, ite_eq_left active, List.range_eq_range',
    List.drop_range', Nat.mul_one, Nat.zero_add, List.range'_eq_map_range,
    ← List.map_take, List.take_range, span, List.range'_eq_map_range]

theorem workspace_bound (positive : 0 < w) {xs b : List A} (member : b ∈ batches w xs) :
    0 < b.length ∧ b.length ≤ min w xs.length := by
  obtain ⟨i, atBatch⟩ := List.mem_iff_getElem?.mp member
  rw [batch_at positive] at atBatch
  split at atBatch
  · cases atBatch
    rw [List.length_take, List.length_drop]
    omega
  · contradiction

-- At a collection barrier each submitted index has exactly one result.
-- Model the indexed collector by reading those slots in submission order.
-- In particular the values themselves need not be distinct.
open MemberOrder (Log read completed_slot)

def restore (ids : List Nat) (done : Log E A) :=
  ids.mapM fun i => (read done i).map (·, i)

theorem indexed_batch (positive : 0 < w) (jobs : List (Except E A))
    {block done : Log E A} (active : block ∈ batches w jobs.zipIdx) (all : block.Perm done) :
    restore (block.map Prod.snd) done = some block := by
  have sub := List.sublist_flatten_of_mem active
  rw [batch_order positive] at sub
  have unique : (done.map Prod.snd).Nodup := by
    apply (all.map Prod.snd).nodup
    apply List.Nodup.sublist (sub.map Prod.snd)
    rw [List.zipIdx_map_snd]
    exact List.nodup_range'
  suffices h : ∀ ps : Log E A, ps ⊆ done → restore (ps.map Prod.snd) done = some ps from
    h block all.subset
  intro ps included
  induction ps with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨value, i⟩ := p
    have hit := (completed_slot unique i value).mpr (included List.mem_cons_self)
    have rest := ih (fun _ h => included (List.mem_cons_of_mem _ h))
    simp [restore, hit] at rest ⊢
    rw [rest]
    rfl

abbrev Merge (S A : Type) := S → Nat → A → S
abbrev Outcome (S E : Type) := S × Option (Nat × E)

-- Keep the state even on error: some consumers have already written
-- earlier columns or accumulated coefficients before observing the error.
def drain (put : Merge S A) (s : S) : Log E A → Outcome S E
  | [] => (s, none)
  | (.error e, i) :: _ => (s, some (i, e))
  | (.ok a, i) :: more => drain put (put s i a) more

def run (put : Merge S A) (s : S) : List (Log E A) → Nat × Outcome S E
  | [] => (0, s, none)
  | b :: later =>
    let part := drain put s b
    if part.2.isSome then (b.length, part)
    else
      let next := run put part.1 later
      (b.length + next.1, next.2)

def evaluate (w : Nat) (put : Merge S A) (s : S) (jobs : List (Except E A)) :=
  run put s (batches w jobs.zipIdx)

private theorem drain_append (put : Merge S A) (s : S) (xs ys : Log E A) :
    drain put s (xs ++ ys) =
      let part := drain put s xs
      if part.2.isSome then part else drain put part.1 ys := by
  induction xs generalizing s with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨v,i⟩ := p
    cases v with
    | error => rfl
    | ok a => exact ih (put s i a)

private theorem run_flat (put : Merge S A) (s : S) (bs : List (Log E A)) :
    (run put s bs).2 = drain put s bs.flatten ∧
      ((run put s bs).2.2 = none → (run put s bs).1 = bs.flatten.length) := by
  induction bs generalizing s with
  | nil => exact ⟨rfl, fun _ => rfl⟩
  | cons b bs ih =>
    have later := ih (drain put s b).1
    rw [List.flatten_cons, drain_append, run]
    cases h : (drain put s b).2 with
    | none =>
      simp only [h, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, List.length_append]
      exact ⟨later.1, fun done => congrArg (b.length + ·) (later.2 done)⟩
    | some failure => simp [h]

theorem serial_merge (positive : 0 < w) (put : Merge S A) (s : S) (jobs : List (Except E A)) :
    (evaluate w put s jobs).2 = drain put s jobs.zipIdx := by
  rw [evaluate, (run_flat _ _ _).1, batch_order positive]

def values (put : Merge S A) (s : S) (ps : List (A × Nat)) :=
  ps.foldl (fun t p => put t p.2 p.1) s

def ready (ps : List (A × Nat)) : Log E A :=
  ps.map (Prod.map Except.ok id)

private theorem drain_ready (put : Merge S A) (s : S) (ps : List (A × Nat)) :
    drain (E := E) put s (ready ps) = (values put s ps, none) := by
  induction ps generalizing s with
  | nil => rfl
  | cons p ps ih => exact ih (put s p.2 p.1)

theorem complete_merge (positive : 0 < w) (put : Merge S A) (s : S) (xs : List A) :
    evaluate (E := E) w put s (xs.map Except.ok) = (xs.length, values put s xs.zipIdx, none) := by
  have result := serial_merge positive put s (xs.map (Except.ok (ε := E)))
  rw [← List.map_zipIdx] at result
  change _ = drain put s (ready xs.zipIdx) at result
  rw [drain_ready] at result
  refine Prod.ext ?_ result
  have done := (run_flat put s (batches w (xs.map (Except.ok (ε := E))).zipIdx)).2
    (congrArg Prod.snd result)
  simpa [evaluate, batch_order positive] using done

-- Exactly one whole batch contains the first failing result. Even if
-- every job after it would also fail, none beyond that batch is started.
private theorem started (positive : 0 < w) (put : Merge S A) (s : S)
    (before : List (A × Nat)) (i : Nat) (e : E) (after : Log E A) :
    let jobs := ready before ++ (Except.error e, i) :: after
    (run put s (batches w jobs)).1 =
      min jobs.length ((before.length / w + 1) * w) := by
  intro jobs
  have nonempty : 0 < jobs.length := by simp [jobs, ready]; omega
  rw [batches, ite_eq_left ⟨positive, nonempty⟩, run]
  by_cases here : before.length < w
  · have first : drain put s (jobs.take w) = (values put s before, some (i, e)) := by
      have len : (ready (E := E) before).length = before.length := List.length_map _
      unfold jobs
      rw [List.take_append, len,
        List.take_of_length_le (by omega), List.take_cons (by omega), drain_append, drain_ready]
      rfl
    simp [first, Nat.div_eq_of_lt here, Nat.min_comm]
  · have first : jobs.take w = ready (before.take w) := by
      unfold jobs
      rw [List.take_append_of_le_length (by simp [ready]; omega), ready, ready, List.map_take]
    have later : jobs.drop w = ready (before.drop w) ++ (Except.error e, i) :: after := by
      unfold jobs
      rw [List.drop_append_of_le_length (by simp [ready]; omega), ready, ready, List.map_drop]
    have step := started positive put (values put s (before.take w)) (before.drop w) i e after
    have div : before.length / w = (before.length - w) / w + 1 := by
      rw [← Nat.add_div_left _ positive, Nat.add_sub_of_le (by omega)]
    rw [first, later, drain_ready]
    simp only [Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
    rw [step, div]
    simp only [jobs, ready, List.length_append, List.length_cons, List.length_map, List.length_drop,
      List.length_take, Nat.succ_mul]
    omega
termination_by before.length
decreasing_by simp; omega

theorem first_failure (positive : 0 < w) (put : Merge S A) (s : S)
    (before : List A) (e : E) (after : List (Except E A)) :
    let jobs := before.map Except.ok ++ Except.error e :: after
    evaluate w put s jobs =
      (min jobs.length ((before.length / w + 1) * w),
       values put s before.zipIdx, some (before.length, e)) := by
  intro jobs
  have split : jobs.zipIdx =
      ready before.zipIdx ++ (.error e, before.length) :: after.zipIdx (before.length + 1) := by
    simp only [jobs, List.zipIdx_append, List.length_map, Nat.zero_add, List.zipIdx_cons,
      ready, List.map_zipIdx]
  apply Prod.ext
  · change (run put s (batches w jobs.zipIdx)).1 = _
    rw [split, started positive, ← split, List.length_zipIdx, List.length_zipIdx]
  · rw [serial_merge positive, split, drain_append, drain_ready]
    rfl

end Bounded
