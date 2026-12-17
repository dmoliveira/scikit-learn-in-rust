import Baselines

namespace OrdinalStorage

-- Exact nonnegative integers on a binary grid: p significand bits,
-- including the implicit bit, and at most e left shifts. We do not
-- assume which neighbor is selected for a value outside this grid.
def OnGrid (p e k : Nat) : Prop :=
  ∃ m t : Nat, m < 2^p ∧ t ≤ e ∧ k = m * 2^t

variable {p e q k : Nat}

-- Once k needs p+q+1 bits, it must be an exact multiple of 2^(q+1).
-- This permits isolated large sentinels beyond the consecutive prefix.
theorem grid_step (room : q < e) (lo : 2^(p+q) ≤ k) (hi : k < 2^(p+(q+1))) :
    OnGrid p e k ↔ 2^(q+1) ∣ k := by
  rw [Nat.pow_add] at lo hi
  constructor
  · rintro ⟨m, t, small, _, rfl⟩
    have need : q+1 ≤ t := by
      apply Nat.le_of_not_gt
      intro h
      have a := Nat.mul_lt_mul_of_pos_right small (Nat.pow_pos (n := t) (by decide : 0 < 2))
      have b := Nat.mul_le_mul_left (2^p) (Nat.pow_le_pow_right (by decide : 0 < 2)
        (show t ≤ q by omega))
      omega
    exact Nat.dvd_trans (Nat.pow_dvd_pow 2 need) (Nat.dvd_mul_left _ _)
  · rintro ⟨m, rfl⟩
    rw [Nat.mul_comm (2^(q+1))] at hi ⊢
    exact ⟨m, q+1, Nat.lt_of_mul_lt_mul_right hi, room, rfl⟩

theorem first_gap (prec : 0 < p) (room : 0 < e) : ¬OnGrid p e (2^p + 1) := by
  have two : 2 ∣ 2^p := by simpa using Nat.pow_dvd_pow 2 prec
  have gt := Nat.one_lt_pow (Nat.ne_of_gt prec) (by decide : 1 < 2)
  have upper : 2^p + 1 < 2^(p+(0+1)) := by rw [Nat.pow_succ]; omega
  rw [grid_step room (by simp) upper, Nat.pow_one, ← Nat.dvd_add_iff_right two]
  decide

-- `none` is the distinguished NaN code, not a disabled policy.
abbrev Code := Option Int
def binary (p e : Nat) : Code → Prop
  | none => True
  | some v => OnGrid p e v.natAbs

def integer (lo : Int) (hi : Nat) : Code → Prop
  | none => False
  | some v => lo ≤ v ∧ v ≤ hi

-- `limit` is the largest code up to which *every* position survives.
def Prefix (fits : Code → Prop) (limit : Nat) : Prop :=
  ∀ n : Nat, (∀ j : Nat, j < n → fits (some j)) ↔ n ≤ limit + 1

theorem binary_prefix (prec : 0 < p) (room : 0 < e) : Prefix (binary p e) (2^p) := by
  intro n
  simp only [binary, Int.natAbs_natCast]
  constructor
  · intro all
    exact Nat.le_of_not_gt fun h => first_gap prec room (all _ h)
  · intro bound j inside
    by_cases small : j < 2^p
    · exact ⟨j, 0, small, Nat.zero_le e, by simp⟩
    have eq : j = 2^p := by omega
    refine ⟨2^(p-1), 1, Nat.pow_lt_pow_right (by decide) (by omega), room, ?_⟩
    rw [eq, Nat.pow_one, ← Nat.pow_succ, show (p-1).succ = p by omega]

theorem integer_prefix {lo : Int} (low : lo ≤ 0) (hi : Nat) : Prefix (integer lo hi) hi := by
  intro n
  simp only [integer]
  constructor
  · intro all
    by_cases h : hi + 1 < n
    · have := all _ h; omega
    · omega
  · intro h j inside; omega

theorem common_prefix {a b : Code → Prop} {u v : Nat} (first : Prefix a u)
    (second : Prefix b v) : Prefix (fun c => a c ∧ b c) (min u v) := by
  intro n
  rw [show (∀ j : Nat, j < n → a (some j) ∧ b (some j)) ↔
      (∀ j : Nat, j < n → a (some j)) ∧ (∀ j : Nat, j < n → b (some j)) from
        ⟨fun h => ⟨fun j hj => (h j hj).1, fun j hj => (h j hj).2⟩,
         fun h j hj => ⟨h.1 j hj, h.2 j hj⟩⟩, first, second]
  omega

-- Each field supplies its ordinary level count and whether it observed
-- a blank. An unknown code, when configured, applies to every field.
abbrev Fields := List (Nat × Bool)

def Used (fields : Fields) (missing : Code) (unknown : Option Code) (c : Code) : Prop :=
  (∃ f ∈ fields, ∃ j : Nat, j < f.1 ∧ c = some (j : Int)) ∨
  (c = missing ∧ ∃ f ∈ fields, f.2) ∨ unknown = some c

def Check (fits : Code → Prop) (limit : Nat) (fields : Fields)
    (missing : Code) (unknown : Option Code) : Prop :=
  ((fields.map Prod.fst).max?.getD 0 ≤ limit + 1) ∧
  ((∃ f ∈ fields, f.2) → fits missing) ∧ ∀ c, unknown = some c → fits c

variable {fits : Code → Prop} {limit : Nat} {fields : Fields} {missing unknown : Code}

private theorem maximum (fields : Fields) (bound : Nat) :
    (fields.map Prod.fst).max?.getD 0 ≤ bound ↔ ∀ f ∈ fields, f.1 ≤ bound := by
  cases h : (fields.map Prod.fst).max? with
  | none => simp [show fields = [] by simpa using List.max?_eq_none_iff.mp h]
  | some n =>
    rw [Option.getD_some, List.max?_le_iff h]
    constructor
    · exact fun le f hf => le _ (List.mem_map_of_mem hf)
    · intro le b hb
      obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hb
      exact le f hf

theorem checked_domain (cap : Prefix fits limit) (fields : Fields)
    (missing : Code) (unknown : Option Code) :
    Check fits limit fields missing unknown ↔ ∀ c, Used fields missing unknown c → fits c := by
  rw [Check, maximum]
  constructor
  · rintro ⟨widths, blanks, unseen⟩ c (⟨f, hf, j, hj, rfl⟩ | ⟨rfl, seen⟩ | miss)
    · exact (cap f.1).mpr (widths f hf) j hj
    · exact blanks seen
    · exact unseen _ miss
  · intro safe
    exact ⟨fun f hf => (cap f.1).mp fun j hj => safe _ (.inl ⟨f, hf, j, hj, rfl⟩),
      fun seen => safe _ (.inr (.inl ⟨rfl, seen⟩)), fun c h => safe c (.inr (.inr h))⟩

-- Only the stored input is cast. Restoring a missing token to position n
-- happens inside the decoder, so n itself need not fit the output dtype.
theorem stored_roundtrip (cap : Prefix fits limit)
    (checked : Check fits limit fields missing (some unknown)) (cast : Code → Code)
    (faithful : ∀ c, fits c → cast c = c) {n : Nat} (seen : (n, true) ∈ fields)
    (reserved : ∀ k : Nat, k < n → some (k : Int) ≠ missing ∧ some (k : Int) ≠ unknown) :
    (∀ k : Nat, k < n → Baselines.ordinalIndex n missing unknown (cast (some k)) = some (k : Int)) ∧
    ((Baselines.ordinalIndex n missing unknown (cast missing) = some (n : Int) ∧
      Baselines.ordinalIndex n missing unknown (cast unknown) = none) ↔
      unknown ≠ missing ∧ some (n : Int) ≠ unknown) := by
  have safe := (checked_domain cap _ _ _).mp checked
  obtain ⟨keys, exceptions⟩ := Baselines.ordinal_roundtrip n missing unknown reserved
  constructor
  · intro k hk
    rw [faithful (some (k : Int)) (safe _ (.inl ⟨_, seen, k, hk, rfl⟩))]
    exact keys k hk
  · rw [faithful missing (safe _ (.inr (.inl ⟨rfl, _, seen, rfl⟩))),
      faithful unknown (safe _ (.inr (.inr rfl)))]
    exact exceptions

-- A wrapped sentinel can pass the inverse's ordinary index check.
theorem wrapped_unknown {n j modulus : Nat} (known : j < n) (size : n ≤ modulus) :
    n ≤ j + modulus ∧ (j + modulus) % modulus = j := by
  rw [Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  omega

end OrdinalStorage
