import Std

namespace CheckpointRead

-- Count calls at two different boundaries. SeqAccess must distinguish
-- end from another element; only an ordinary seed invokes the payload
-- decoder. An invalid entry can be either malformed or rejected by the
-- field check. Framing and any buffering by the format are external.
inductive Stop where
  | done | entry | excess | hint | short
  deriving DecidableEq, Repr

structure Trace (A : Type) where
  stop : Stop
  requests : Nat
  decodes : Nat
  values : List A
  deriving Repr

variable {A : Type} {xs ys : List A} {lo cap : Nat} {hint : Option Nat} {ok : A → Bool}

def scan (ok : A → Bool) : Nat → List A → Trace A
  | _, [] => ⟨.done, 1, 0, []⟩
  | 0, _ :: _ => ⟨.excess, 1, 0, []⟩
  | k+1, x :: rest =>
    if ok x then
      let t := scan ok k rest
      ⟨t.stop, t.requests + 1, t.decodes + 1, x :: t.values⟩
    else ⟨.entry, 1, 1, []⟩

def finish (lo : Nat) (t : Trace A) : Trace A :=
  {t with stop := if t.stop = Stop.done ∧ t.values.length < lo then .short else t.stop}

def read (ok : A → Bool) (lo cap : Nat) (hint : Option Nat) (xs : List A) : Trace A :=
  if hint.getD 0 > cap then ⟨.hint, 0, 0, []⟩ else finish lo (scan ok cap xs)

-- Internally decoded prefixes on rejection are not published.
def Trace.output (t : Trace A) := if t.stop = .done then some t.values else none

-- Independently count the longest usable prefix. One further request
-- always occurs; its payload is decoded only at an in-range failure.
theorem scan_spec (ok : A → Bool) (cap : Nat) (xs : List A) :
    let good := (xs.take cap).takeWhile ok
    let n := good.length
    scan ok cap xs =
      ⟨if n = xs.length then .done else if n = cap then .excess else .entry,
       n + 1, min (n+1) (min cap xs.length), good⟩ := by
  induction xs generalizing cap with
  | nil => simp [scan]
  | cons x xs ih =>
    cases cap with
    | zero => simp [scan]
    | succ cap =>
      cases h : ok x <;> simp [scan, h, ih, Nat.succ_min_succ]

theorem rejected_hint (ok : A → Bool) (lo : Nat) (big : hint.getD 0 > cap) (xs : List A) :
    read ok lo cap hint xs = ⟨.hint, 0, 0, []⟩ := by
  simp [read, big]

theorem work (ok : A → Bool) (lo : Nat) (fits : hint.getD 0 ≤ cap) (xs : List A) :
    let t := read ok lo cap hint xs
    t.values = (xs.takeWhile ok).take cap ∧
      t.requests = t.values.length + 1 ∧ t.decodes = min t.requests (min cap xs.length) := by
  simp [read, Nat.not_lt.mpr fits, finish, scan_spec, List.take_takeWhile]

-- A bad, absent or understated hint cannot increase either bound.
theorem bounded (ok : A → Bool) (lo cap : Nat) (hint : Option Nat) (xs : List A) :
    let t := read ok lo cap hint xs
    t.values.length ≤ t.decodes ∧ t.decodes ≤ cap ∧
      t.decodes ≤ t.requests ∧ t.requests ≤ cap + 1 := by
  by_cases big : hint.getD 0 > cap
  · simp [rejected_hint ok lo big]
  · obtain ⟨kept, req, dec⟩ := work ok lo (Nat.le_of_not_gt big) xs
    have count := congrArg List.length kept
    rw [List.length_take] at count
    have le := (List.takeWhile_prefix (l := xs) ok).length_le
    dsimp
    omega

theorem passed (valid : ∀ x ∈ xs, ok x = true) : xs.takeWhile ok = xs := by
  simpa using (List.takeWhile_append_of_pos (l₂ := []) valid)

theorem exact_end (valid : ∀ x ∈ xs, ok x = true) (fits : hint.getD 0 ≤ cap)
    (low : lo ≤ xs.length) (high : xs.length ≤ cap) :
    read ok lo cap hint xs = ⟨.done, xs.length + 1, xs.length, xs⟩ := by
  simp [read, Nat.not_lt.mpr fits, scan_spec, List.take_of_length_le high, passed valid,
    finish, Nat.not_lt.mpr low, Nat.min_eq_right high]

-- The first extra value can even be undecodable. Its contents and all
-- later values are immaterial, with no assumption on the later producer.
theorem full_probe (valid : ∀ x ∈ xs, ok x = true) (full : xs.length = cap)
    (fits : hint.getD 0 ≤ cap) (lo : Nat) (extra : A) (tail : List A) :
    read ok lo cap hint (xs ++ extra :: tail) = ⟨.excess, cap + 1, cap, xs⟩ := by
  subst cap
  simp [read, Nat.not_lt.mpr fits, scan_spec, passed valid, finish,
    Nat.min_eq_left (show xs.length ≤ xs.length + (tail.length+1) by omega)]

theorem first_failure (valid : ∀ x ∈ xs, ok x = true) (room : xs.length < cap)
    (fits : hint.getD 0 ≤ cap) (lo : Nat) {x : A} (bad : ok x = false) (tail : List A) :
    read ok lo cap hint (xs ++ x :: tail) = ⟨.entry, xs.length+1, xs.length+1, xs⟩ := by
  have kept : ((xs ++ x :: tail).take cap).takeWhile ok = xs := by
    rw [← List.take_takeWhile, List.takeWhile_append_of_pos valid]
    simp [bad, List.take_of_length_le (Nat.le_of_lt room)]
  simp [read, Nat.not_lt.mpr fits, scan_spec, kept, finish, Nat.ne_of_lt room,
    Nat.min_eq_left (show xs.length + 1 ≤ min cap (xs.length + (tail.length+1)) by omega)]

theorem complete (ok : A → Bool) (cap : Nat) (xs : List A) :
    (scan ok cap xs).stop = .done ↔ xs.length ≤ cap ∧ ∀ x ∈ xs, ok x = true := by
  induction xs generalizing cap with
  | nil => simp [scan]
  | cons x xs ih =>
    cases cap with
    | zero => simp [scan]
    | succ cap => cases h : ok x <;> simp [scan, h, ih]

theorem decoded (ok : A → Bool) (lo cap : Nat) (hint : Option Nat) (xs ys : List A) :
    (read ok lo cap hint xs).output = some ys ↔
      hint.getD 0 ≤ cap ∧ lo ≤ xs.length ∧ xs.length ≤ cap ∧
        (∀ x ∈ xs, ok x = true) ∧ xs = ys := by
  constructor
  · intro h
    by_cases big : hint.getD 0 > cap
    · simp [rejected_hint ok lo big, Trace.output] at h
    have fit := Nat.le_of_not_gt big
    obtain ⟨kept, _⟩ := work ok lo fit xs
    unfold Trace.output at h
    split at h
    · rename_i done
      simp only [read, ite_eq_right big, finish] at done kept h
      split at done
      · contradiction
      · rename_i notShort
        obtain ⟨high, valid⟩ := (complete ..).mp done
        rw [passed valid, List.take_of_length_le high] at kept
        have low := Nat.le_of_not_gt (fun lt => notShort ⟨done, lt⟩)
        rw [kept] at low h
        exact ⟨fit, low, high, valid, Option.some.inj h⟩
    · contradiction
  · rintro ⟨fit, low, high, valid, rfl⟩
    simp [exact_end valid fit low high, Trace.output]

def Honest (hint : Option Nat) (xs : List A) := hint = none ∨ hint = some xs.length

theorem hint_irrelevant (ok : A → Bool) (lo cap : Nat) (h : Honest hint xs) :
    (read ok lo cap hint xs).output = (read ok lo cap none xs).output := by
  apply Option.ext
  intro ys
  rw [decoded, decoded]
  rcases h with rfl | rfl <;> simp
  exact fun _ fit _ _ => fit

-- To reject long input without an extra request one would also have to
-- reject the same prefix when it is the entire sequence.
theorem lookahead (ok : A → Bool) (xs : List A) (valid : ∀ x ∈ xs, ok x = true)
    (lo : Nat) (low : lo ≤ xs.length) (x : A) :
    (xs ++ [x]).take xs.length = xs ∧
      (read ok lo xs.length none xs).output = some xs ∧
      (read ok lo xs.length none (xs ++ [x])).output = none := by
  have fit : (none : Option Nat).getD 0 ≤ xs.length := Nat.zero_le _
  simp [exact_end valid fit low (Nat.le_refl _), full_probe valid rfl fit, Trace.output]

-- Conversely, the first cap payloads plus just one bit (another entry
-- exists) determine even the work counts and the rejected prefix.
theorem no_extra_payload (ok : A → Bool) (lo : Nat) (hint : Option Nat)
    (same : xs.take cap = ys.take cap) (endAt : xs.length ≤ cap ↔ ys.length ≤ cap) :
    read ok lo cap hint xs = read ok lo cap hint ys := by
  by_cases small : xs.length ≤ cap
  · rw [List.take_of_length_le small, List.take_of_length_le (endAt.mp small)] at same
    rw [same]
  have large : cap < ys.length := by omega
  have more : cap < xs.length := by omega
  have le := (List.takeWhile_prefix (l := ys.take cap) ok).length_le
  rw [List.length_take] at le
  simp only [read, scan_spec, same, Nat.min_eq_left (Nat.le_of_lt large),
    Nat.min_eq_left (Nat.le_of_lt more),
    ite_eq_right (show ((ys.take cap).takeWhile ok).length ≠ xs.length by omega),
    ite_eq_right (show ((ys.take cap).takeWhile ok).length ≠ ys.length by omega)]

end CheckpointRead
