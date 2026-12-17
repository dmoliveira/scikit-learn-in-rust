import FoldColumns
import LabelIdentity
import Voting

namespace MemberLabels

open ClassColumns FoldColumns LabelIdentity

-- The input tag belongs to the first consumer. The vocabulary belongs
-- to the final predictor. A frozen pipeline itself is a single stage.
def locked : Input → Bool
  | .frozen _ => true
  | .seq _ b => locked b
  | _ => false

-- Keep even a disabled terminal step here: it does not forward the
-- preceding transformer's classes as a classifier's predictions.
def stages : Input → List (Option Bool × Bool)
  | .skip => [(none, false)]
  | .fit b => [(some b, false)]
  | .frozen _ => [(some false, true)]
  | .seq a b => stages a ++ stages b

theorem pipeline_ends (p : Input) :
    first p = ((stages p).filterMap Prod.fst).head? ∧
    ((stages p).map Prod.snd).getLast? = some (locked p) := by
  induction p with
  | seq a b left right =>
    simp only [first, stages, locked, List.filterMap_append, List.head?_append,
      List.map_append, List.getLast?_append, ← left.1, ← right.1, right.2]
    exact ⟨trivial, rfl⟩
  | _ => exact ⟨rfl, rfl⟩

-- Keys and code tokens are ranks in one common exact order. Their
-- positions, not the tokens, are the dense integer indices. This admits
-- arbitrary overlap (e.g. keys [1,2] and codes [0,1]) and disjoint types.
variable {keys codes reported d : List Nat}

local instance (d reported : List Nat) : Decidable (Valid d reported) := by
  unfold Valid
  infer_instance

def complete (d reported : List Nat) : Bool :=
  decide (reported ≠ [] ∧ Valid d reported ∧ reported.length = d.length)

private theorem checked (sorted : d.Pairwise (· < ·)) :
    complete d reported = true ↔ reported ≠ [] ∧ reported.Perm d := by
  simp only [complete, decide_eq_true_eq, complete_columns sorted]

-- Only a frozen output has the fallback. Ordinary fits receive codes;
-- their actual answers and probability columns are checked downstream.
def resolve (fixed : Bool) (keys codes reported : List Nat) : Option (List Nat) :=
  if !fixed then some codes
  else if complete keys reported then some keys
  else if complete codes reported then some codes
  else none

theorem common_vocabulary (ordered : keys.Pairwise (· < ·)) (sorted : codes.Pairwise (· < ·))
    (raw : reported.Perm keys) (encoded : reported.Perm codes) : keys = codes := by
  exact (same_declaration sorted ordered).mpr fun _ =>
    (raw.symm.trans encoded).mem_iff

-- Trying the original vocabulary first cannot select a conflicting
-- interpretation. The result is independent of the fitted column order.
theorem frozen_domain (ordered : keys.Pairwise (· < ·)) (sorted : codes.Pairwise (· < ·)) :
    resolve true keys codes reported = some d ↔
      (d = keys ∨ d = codes) ∧ reported ≠ [] ∧ reported.Perm d := by
  simp only [resolve, Bool.not_true, Bool.false_eq_true, ↓reduceIte, checked ordered, checked sorted]
  split
  · rename_i raw
    constructor
    · rintro eq
      cases eq
      exact ⟨Or.inl rfl, raw⟩
    · rintro ⟨rfl | rfl, _, perm⟩
      · rfl
      · rw [common_vocabulary ordered sorted raw.2 perm]
  · rename_i noRaw
    split
    · rename_i encoded
      constructor
      · rintro eq
        cases eq
        exact ⟨Or.inr rfl, encoded⟩
      · rintro ⟨rfl | rfl, full⟩
        · exact (noRaw full).elim
        · rfl
    · rename_i noCodes
      constructor
      · simp
      · rintro ⟨rfl | rfl, full⟩
        · exact (noRaw full).elim
        · exact (noCodes full).elim

theorem rejected_domain (ordered : keys.Pairwise (· < ·)) (sorted : codes.Pairwise (· < ·)) :
    resolve true keys codes reported = none ↔
      reported = [] ∨ (¬reported.Perm keys ∧ ¬reported.Perm codes) := by
  simp only [resolve, Bool.not_true, Bool.false_eq_true, ↓reduceIte, checked ordered, checked sorted]
  split
  · grind
  · split <;> grind

-- When can the reported vocabulary be omitted? A decoder seeing only
-- the answer can work on both domains iff every shared token has the
-- same position. A constant batch supplies no more information.
def Reads (f : Nat → Nat) (d : List Nat) := ∀ x ∈ d, f x = slot d x

theorem prediction_only (keys codes : List Nat) :
    (∃ f, Reads f keys ∧ Reads f codes) ↔
      ∀ x ∈ keys, x ∈ codes → slot keys x = slot codes x := by
  constructor
  · rintro ⟨f, raw, encoded⟩ x a b
    rw [← raw x a, encoded x b]
  · intro same
    refine ⟨fun x => if x ∈ keys then slot keys x else slot codes x, ?_, ?_⟩
    · intro x h
      exact ite_eq_left h
    · intro x h
      dsimp only
      split
      · exact same _ (by assumption) h
      · rfl

example : ¬∃ f, Reads f [1, 2] ∧ Reads f [0, 1] := by
  rw [prediction_only]
  intro same
  exact absurd (same 1 (by decide) (by decide)) (by decide)

structure Reply where
  fixed : Bool
  fitted : List Nat
  value : Nat

def answer (keys codes : List Nat) (r : Reply) :=
  (resolve r.fixed keys codes r.fitted).bind fun domain => lookup domain r.value

def Represents (keys codes : List Nat) (r : Reply) (i : Nat) :=
  if r.fixed then
    ∃ domain, (domain = keys ∨ domain = codes) ∧ r.fitted.Perm domain ∧ domain[i]? = some r.value
  else codes[i]? = some r.value

private theorem lookup_pos (sorted : d.Pairwise (· < ·)) (x i : Nat) :
    lookup d x = some i ↔ d[i]? = some x := by
  rw [lookup, binary_cut sorted]
  split
  · rename_i hit
    exact ⟨fun eq => Option.some.inj eq ▸ hit, fun h => congrArg some (ordered_slot sorted h)⟩
  · rename_i miss
    exact ⟨by simp, fun h => (miss ((checked_slot sorted x).mpr (List.mem_of_getElem? h))).elim⟩

theorem member_code (ordered : keys.Pairwise (· < ·)) (sorted : codes.Pairwise (· < ·))
    (r : Reply) (i : Nat) : answer keys codes r = some i ↔ Represents keys codes r i := by
  unfold Represents answer
  split
  · rename_i fixed
    simp only [fixed, Option.bind_eq_some_iff, frozen_domain ordered sorted]
    constructor
    · rintro ⟨domain, ⟨either, _, perm⟩, hit⟩
      refine ⟨domain, either, perm, (lookup_pos ?_ _ _).mp hit⟩
      rcases either with rfl | rfl <;> assumption
    · rintro ⟨domain, either, perm, hit⟩
      have present := perm.mem_iff.mpr (List.mem_of_getElem? hit)
      refine ⟨domain, ⟨either, List.ne_nil_of_mem present, perm⟩, (lookup_pos ?_ _ _).mpr hit⟩
      rcases either with rfl | rfl <;> assumption
  · rename_i fresh
    simp only [resolve, Bool.eq_false_iff.mpr fresh, Bool.not_false, ↓reduceIte, Option.bind_some]
    exact lookup_pos sorted _ _

-- The stack's final response is decoded through the caller's keys,
-- including when that same scalar is a different class in the other domain.
theorem final_label (ordered : keys.Pairwise (· < ·)) (sorted : codes.Pairwise (· < ·))
    (r : Reply) (x : Nat) :
    ((answer keys codes r).bind fun i => keys[i]?) = some x ↔
      x ∈ keys ∧ Represents keys codes r (slot keys x) := by
  simp only [Option.bind_eq_some_iff, member_code ordered sorted]
  constructor
  · rintro ⟨i, h, atKey⟩
    exact ⟨List.mem_of_getElem? atKey, by rwa [ordered_slot ordered atKey]⟩
  · rintro ⟨known, h⟩
    exact ⟨_, h, (checked_slot ordered _).mpr known⟩

-- A row of mixed voters or one member's column of hard stack features.
-- Per-reply indices on the right are the independent specification.
theorem mixed_codes (ordered : keys.Pairwise (· < ·)) (sorted : codes.Pairwise (· < ·))
    (row : List (Reply × Nat)) :
    (row.map Prod.fst).mapM (answer keys codes) = some (row.map Prod.snd) ↔
      ∀ p ∈ row, Represents keys codes p.1 p.2 := by
  induction row with
  | nil => simp
  | cons p tail ih =>
    rw [List.map_cons, List.map_cons, List.mapM_cons, List.forall_mem_cons, ← ih,
      ← member_code ordered sorted]
    cases answer keys codes p.1 <;> cases (tail.map Prod.fst).mapM (answer keys codes) <;> simp

theorem mixed_winner (ordered : keys.Pairwise (· < ·)) (sorted : codes.Pairwise (· < ·))
    (row : List (Reply × Nat)) (valid : ∀ p ∈ row, Represents keys codes p.1 p.2)
    (ws : List Int) (count : row.length = ws.length) (active : row ≠ [])
    (add : Int → Int → Int) :
    let ids := row.map Prod.snd
    let votes := ids.zip ws
    ((row.map Prod.fst).mapM (answer keys codes)).map (fun cs =>
        Voting.choose (Voting.tally add (cs.zip ws) (fun _ => 0)) cs) =
      some (Selection.bestIndex (Voting.tally add votes (fun _ => 0)) (Voting.lastCode ids + 1)) := by
  intro ids votes
  rw [(mixed_codes ordered sorted row).mpr valid, Option.map_some]
  apply congrArg some
  apply Voting.hard_search _ _ (by simpa using active)
  intro j miss
  apply Voting.untouched_bin
  rwa [List.map_fst_zip (by simp [count])]

-- Normalize *reported* labels, preserving their order and the values
-- paired with them. The same scatter is then usable in dense code space.
variable {α : Type}

theorem code_scatter (sorted : d.Pairwise (· < ·)) (known : reported ⊆ d)
    (values : List α) (init : Nat → α) :
    spread d (reported.zip values) init =
      spread (List.range d.length) ((reported.map (slot d)).zip values) init := by
  induction reported generalizing values init with
  | nil => rfl
  | cons x xs ih =>
    cases values with
    | nil => rfl
    | cons y ys =>
      have hit := (checked_slot sorted x).mpr (known List.mem_cons_self)
      have pos := ordered_slot List.pairwise_lt_range
        (List.getElem?_range (List.getElem?_eq_some_iff.mp hit).choose)
      simp only [List.map_cons, List.zip_cons_cons, spread, List.foldl_cons, pos]
      exact ih (fun _ h => known (List.mem_cons_of_mem _ h)) _ _

theorem frozen_columns (ordered : keys.Pairwise (· < ·)) (sorted : codes.Pairwise (· < ·))
    (width : keys.length = codes.length) (accepted : resolve true keys codes reported = some d)
    (values : List α) (zero : α) :
    (reported.map (slot d)).Perm (List.range keys.length) ∧
      aligned d reported values zero =
        aligned (List.range keys.length) (reported.map (slot d)) values zero := by
  obtain ⟨either, _, perm⟩ := (frozen_domain ordered sorted).mp accepted
  have order : d.Pairwise (· < ·) := by rcases either with rfl | rfl <;> assumption
  have size : keys.length = d.length := by rcases either with rfl | rfl <;> simp [width]
  rw [size]
  exact ⟨complete_writes order perm, code_scatter order perm.subset _ _⟩

structure Block where
  fixed : Bool
  fitted : List Nat
  domain : List Nat
  values : List Rat

def Ready (keys codes : List Nat) (b : Block) :=
  resolve b.fixed keys codes b.fitted = some b.domain ∧
  (b.fixed = false → b.fitted.Perm codes) ∧ b.fitted.length = b.values.length

-- Direct specification: ask each member for the value paired with the
-- token at position c in its own vocabulary. The signed mean agrees even
-- when the total weight vanishes (both sides then return none).
theorem mixed_average (ordered : keys.Pairwise (· < ·)) (sorted : codes.Pairwise (· < ·))
    (width : keys.length = codes.length) (c : Nat) (inside : c < keys.length)
    (blocks : List Block) (ws : List Rat) (count : blocks.length = ws.length)
    (ready : ∀ b ∈ blocks, Ready keys codes b) :
    let values := blocks.map fun b => aligned b.domain b.fitted b.values 0 c
    (values.zip ws).length = blocks.length ∧
      Voting.average (values.zip ws) = Voting.average ((blocks.map fun b =>
        ((b.fitted.zip b.values).lookup (b.domain[c]?.getD 0)).getD 0).zip ws) := by
  refine ⟨by simp [count], ?_⟩
  congr 2
  apply List.map_congr_left
  intro b hb
  obtain ⟨selected, fresh, shape⟩ := ready b hb
  have checkedBlock : (b.domain = keys ∨ b.domain = codes) ∧ b.fitted.Perm b.domain := by
    cases h : b.fixed <;> rw [h] at selected
    · have eq : codes = b.domain := Option.some.inj selected
      rw [← eq]
      exact ⟨Or.inr rfl, fresh h⟩
    · obtain ⟨either, _, perm⟩ := (frozen_domain ordered sorted).mp selected
      exact ⟨either, perm⟩
  obtain ⟨either, perm⟩ := checkedBlock
  have order : b.domain.Pairwise (· < ·) := by rcases either with eq | eq <;> rwa [eq]
  have bound : c < b.domain.length := by rcases either with eq | eq <;> rw [eq] <;> omega
  rw [List.getElem?_eq_getElem bound, Option.getD_some]
  exact aligned_column order ((complete_columns order).mpr perm).1 b.values shape 0
    (List.getElem?_eq_getElem bound)

-- A reversed one-column response is complemented (probability units)
-- or negated (margin units) against the selected vocabulary, not the
-- caller's scalar spelling of the positive class.
theorem frozen_binary {a b : Nat} (ordered : keys.Pairwise (· < ·))
    (sorted : codes.Pairwise (· < ·)) (accepted : resolve true keys codes reported = some [a, b])
    (total positive : Int) :
    let reportedValue := if reported[1]? = some b then positive else total - positive
    (if reported = [a, b] then reportedValue else total - reportedValue) = positive := by
  obtain ⟨either, _, perm⟩ := (frozen_domain ordered sorted).mp accepted
  have order : [a, b].Pairwise (· < ·) := by rcases either with rfl | rfl <;> assumption
  exact binary_response a b (by simpa using order) total positive perm

end MemberLabels
