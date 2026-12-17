import Std

namespace MonitorSuffix

-- Compare losses (or negated validation scores) on an ordered scale.
-- cut b represents the *computed* cutoff at best b. Only monotonicity is
-- needed; this does not replace rounded subtraction by exact subtraction.
abbrev Cut := Int → Int
def Ordered (cut : Cut) := ∀ a b, a ≤ b → cut a ≤ cut b
def Minimum (b : Int) (xs : List Int) := b ∈ xs ∧ ∀ x ∈ xs, b ≤ x

-- The prefix before the stale tail is read newest first. A monitor
-- might have started anywhere, but not at or before a better observation.
def Candidate (target : Int) (xs : List Int) (b : Int) :=
  target ≤ b ∧ ∃ part, part <+: xs ∧ Minimum b part

theorem candidate_cons (target x b : Int) (xs : List Int) :
    Candidate target (x :: xs) b ↔
    target ≤ x ∧ (b = x ∨ (b ≤ x ∧ Candidate target xs b)) := by
  constructor
  · rintro ⟨lo, part, ⟨rest, eq⟩, hit, least⟩
    cases part with
    | nil => simp at hit
    | cons a tail =>
      simp only [List.cons_append, List.cons.injEq] at eq
      obtain ⟨rfl, rfl⟩ := eq
      have h := least a (by simp)
      refine ⟨by omega, ?_⟩
      rcases List.mem_cons.mp hit with same | mem
      · exact .inl same
      · exact .inr ⟨h, lo, tail, ⟨rest, rfl⟩, mem, fun y p => least y (by simp [p])⟩
  · rintro ⟨lo, rfl | ⟨le, bound, part, ⟨rest, rfl⟩, hit, least⟩⟩
    · exact ⟨lo, [b], ⟨xs, rfl⟩, by simp [Minimum]⟩
    · refine ⟨bound, x :: part, ⟨rest, rfl⟩, by simp [hit], ?_⟩
      intro y mem
      rcases List.mem_cons.mp mem with rfl | h
      · exact le
      · exact least y h

def anchor (target : Int) : List Int → Option Int
  | [] => none
  | x :: xs =>
    if x < target then none else some (min x ((anchor target xs).getD x))

theorem anchor_possible {target b : Int} {xs : List Int} (found : anchor target xs = some b) :
    Candidate target xs b := by
  induction xs generalizing b with
  | nil => simp [anchor] at found
  | cons x xs ih =>
    rw [anchor] at found
    split at found
    · contradiction
    cases eq : anchor target xs with
    | none =>
      simp [eq] at found
      exact (candidate_cons ..).mpr ⟨by omega, .inl found.symm⟩
    | some v =>
      simp only [eq, Option.getD_some, Option.some.injEq] at found
      refine (candidate_cons ..).mpr ⟨by omega, ?_⟩
      by_cases h : x ≤ v
      · exact .inl (by omega)
      · have : b = v := by omega
        exact .inr ⟨by omega, this.symm ▸ ih eq⟩

theorem anchor_least {target b : Int} {xs : List Int} (possible : Candidate target xs b) :
    ∃ a, anchor target xs = some a ∧ a ≤ b := by
  induction xs with
  | nil =>
    obtain ⟨_, part, before, mem, _⟩ := possible
    have len := before.length_le
    have := List.length_pos_of_mem mem
    rw [List.length_nil] at len
    omega
  | cons x xs ih =>
    obtain ⟨lo, cases⟩ := (candidate_cons ..).mp possible
    rw [anchor, ite_eq_right (by omega)]
    refine ⟨_, rfl, ?_⟩
    rcases cases with rfl | ⟨_, prev⟩
    · exact Int.min_le_left ..
    · obtain ⟨a, eq, le⟩ := ih prev
      simp only [eq, Option.getD_some]
      omega

-- Independent requirement for the final consecutive stale observations.
-- An improvement smaller than tolerance can change the running minimum
-- *without* resetting the count.
def Stalls (cut : Cut) (target b : Int) : List Int → Prop
  | [] => b = target
  | x :: xs => cut b < x ∧ Stalls cut target (min b x) xs

theorem final_minimum {cut target b xs} (stalls : Stalls cut target b xs) :
    target ≤ b ∧ ∀ x ∈ xs, target ≤ x := by
  induction xs generalizing b with
  | nil => simp [Stalls] at stalls; simp [stalls]
  | cons x xs ih =>
    rw [Stalls] at stalls
    obtain ⟨le, later⟩ := ih stalls.2
    simp only [List.forall_mem_cons]
    exact ⟨by omega, by omega, later⟩

theorem lower_start {cut : Cut} (ordered : Ordered cut) {target low high xs}
    (bounds : target ≤ low ∧ low ≤ high) (ok : Stalls cut target high xs) :
    Stalls cut target low xs := by
  induction xs generalizing low high with
  | nil => simp only [Stalls] at *; omega
  | cons x xs ih =>
    have le := ordered _ _ bounds.2
    have later := (final_minimum ok).2 x (by simp)
    rw [Stalls] at ok ⊢
    exact ⟨by omega, ih (by omega) ok.2⟩

def run (cut : Cut) (b : Int) (count : Nat) : List Int → Int × Nat
  | [] => (b, count)
  | x :: xs => run cut (min b x) (if cut b < x then count + 1 else 0) xs

theorem count_bound (cut : Cut) (b : Int) (count : Nat) (xs : List Int) :
    (run cut b count xs).2 ≤ count + xs.length := by
  induction xs generalizing b count with
  | nil => simp [run]
  | cons x xs ih =>
    rw [run, List.length_cons]
    apply Nat.le_trans (ih ..)
    split <;> omega

theorem replay_iff (cut : Cut) (target b : Int) (count : Nat) (xs : List Int) :
    run cut b count xs = (target, count + xs.length) ↔ Stalls cut target b xs := by
  induction xs generalizing b count with
  | nil => simp [run, Stalls]
  | cons x xs ih =>
    rw [run, Stalls, List.length_cons, show count + (xs.length + 1) = count + 1 + xs.length by omega]
    split
    · rename_i h
      rw [ih, and_iff_right h]
    · rename_i h
      have bound := count_bound cut (min b x) 0 xs
      refine iff_of_false (fun eq => ?_) (fun ok => h ok.1)
      rw [eq] at bound
      simp at bound
      omega

def check (cut : Cut) (target : Int) (before tail : List Int) :=
  ∃ a, anchor target before.reverse = some a ∧
    run cut a 0 tail = (target, tail.length)

-- The old history may predate a change of tolerance or monitor. Only a
-- nonempty suffix needs to supply the pre-tail best. Allow a counter
-- reset (e.g. an adaptive rate reduction) at the boundary, not inside
-- the stale tail. No claim that a particular solver made that reduction.
theorem possible_start {cut : Cut} (ordered : Ordered cut) (target : Int) (before tail : List Int) :
    check cut target before tail ↔
    ∃ part b, part <:+ before ∧ Minimum b part ∧ Stalls cut target b tail := by
  have replay (a : Int) : run cut a 0 tail = (target, tail.length) ↔ Stalls cut target a tail := by
    simpa using replay_iff cut target a 0 tail
  constructor
  · rintro ⟨a, found, ok⟩
    obtain ⟨_, part, pre, hit, least⟩ := anchor_possible found
    exact ⟨part.reverse, a, by simpa using pre.reverse, ⟨List.mem_reverse.mpr hit,
      fun x mem => least x (List.mem_reverse.mp mem)⟩, (replay a).mp ok⟩
  · rintro ⟨part, b, sub, ⟨hit, least⟩, stalls⟩
    have possible : Candidate target before.reverse b :=
      ⟨(final_minimum stalls).1, part.reverse, sub.reverse, List.mem_reverse.mpr hit,
        fun x mem => least x (List.mem_reverse.mp mem)⟩
    obtain ⟨a, eq, le⟩ := anchor_least possible
    exact ⟨a, eq, (replay a).mpr (lower_start ordered ⟨(anchor_possible eq).1, le⟩ stalls)⟩

def accepts (cut : Cut) (target : Int) (count : Nat) (history : List Int) :=
  count < history.length ∧
    check cut target (history.take (history.length - count)) (history.drop (history.length - count))

theorem snapshot_iff {cut : Cut} (ordered : Ordered cut) (target : Int) (count : Nat)
    (history : List Int) :
    accepts cut target count history ↔
    ∃ older active tail b, history = older ++ active ++ tail ∧ tail.length = count ∧
      Minimum b active ∧ Stalls cut target b tail := by
  rw [accepts, possible_start ordered]
  constructor
  · rintro ⟨lt, part, b, ⟨older, eq⟩, best, stalls⟩
    refine ⟨older, part, _, b, ?_, by rw [List.length_drop]; omega, best, stalls⟩
    rw [eq, List.take_append_drop]
  · rintro ⟨older, active, tail, b, rfl, rfl, best, stalls⟩
    have := List.length_pos_of_mem best.1
    rw [List.length_append, Nat.add_sub_cancel, List.take_left, List.drop_left]
    exact ⟨by rw [List.length_append]; omega, active, b, ⟨older, rfl⟩, best, stalls⟩

-- Validation epochs also log training loss. Removing as many initial
-- entries as there were validation scores cannot remove a loss from a
-- later uninterrupted training-only monitor, whatever the earlier order.
theorem training_suffix (earlier : List (Int × Bool)) (current : List Int) :
    current <:+ ((earlier.map Prod.fst ++ current).drop
      (earlier.filter Prod.snd).length) := by
  have le : (earlier.filter Prod.snd).length ≤ (earlier.map Prod.fst).length := by
    simpa using List.length_filter_le Prod.snd earlier
  rw [List.drop_append_of_le_length le]
  exact ⟨_, rfl⟩

theorem extends_history {cut : Cut} (ordered : Ordered cut) {target count history}
    (ok : accepts cut target count history) (prior : List Int) :
    accepts cut target count (prior ++ history) := by
  obtain ⟨older, active, tail, b, rfl, n, best, stalls⟩ := (snapshot_iff ordered ..).mp ok
  exact (snapshot_iff ordered ..).mpr
    ⟨prior ++ older, active, tail, b, by simp [List.append_assoc], n, best, stalls⟩

end MonitorSuffix
