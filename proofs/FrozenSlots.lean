import NestedParams

namespace FrozenSlots

open NestedParams (Path Edits)

-- After resolving replacements, a path ending in "estimator" may
-- retarget a frozen wrapper. Addresses identify mutable wrappers;
-- values A identify the fitted models, which can be shared freely.
-- live includes the template, parameter dictionary and previous winner.
structure Layout where
  paths : List Path
  owner : Path → Nat
  live : List Nat

def Separate (l : Layout) := ∀ p ∈ l.paths, l.owner p ∉ l.live

def Private (l : Layout) :=
  ∀ p ∈ l.paths, l.owner p ∉ l.live ∧ ∀ q ∈ l.paths, l.owner p = l.owner q → p = q

variable {A M : Type} {l : Layout} {p : Path} {edits : Edits A}

def set (l : Layout) (heap : Nat → A) (edit : Path × A) (addr : Nat) :=
  if addr = l.owner edit.1 then edit.2 else heap addr

def Allowed (l : Layout) (edits : Edits A) := ∀ e ∈ edits, e.1 ∈ l.paths

-- A fitted member must survive template edits, even when the same
-- editable wrapper occurs several times in the template. No requirement
-- that these template paths behave independently of one another.
theorem template_bindings (apart : Separate l) (ok : Allowed l edits) (heap : Nat → A) :
    l.live.map (edits.foldl (set l) heap) = l.live.map heap := by
  induction edits generalizing heap with
  | nil => rfl
  | cons e es ih =>
    rw [List.foldl_cons, ih (fun a ha => ok a (List.mem_cons_of_mem _ ha))]
    exact List.map_congr_left fun addr saved =>
      ite_eq_right (fun eq : addr = l.owner e.1 => apart _ (ok e List.mem_cons_self) (eq ▸ saved))

-- Separation is also necessary if every allowed replacement must be
-- safe. A single edit can distinguish a shared wrapper from shared data.
theorem fitted_iff (l : Layout) :
    Separate l ↔ ∀ (edits : Edits Bool) (heap : Nat → Bool), Allowed l edits →
      l.live.map (edits.foldl (set l) heap) = l.live.map heap := by
  refine ⟨fun apart _ heap ok => template_bindings apart ok heap, ?_⟩
  intro safe p active hit
  have same := safe [(p, true)] (fun _ => false) (by simpa [Allowed] using active)
  have := List.map_inj_left.mp same _ hit
  simp [set] at this

-- This holds even if a callback raises after any prefix of the writes.
theorem live_wrapper (own : Private l) (ok : Allowed l edits) (heap : Nat → A)
    {addr : Nat} (saved : addr ∈ l.live) :
    edits.foldl (set l) heap addr = heap addr :=
  List.map_inj_left.mp (template_bindings (fun p hp => (own p hp).1) ok heap) _ saved

-- A trace may write the same path more than once. The final value
-- depends on its last write or, if absent, on its initial binding.
theorem local_value (own : Private l) (ok : Allowed l edits) (heap : Nat → A)
    (active : p ∈ l.paths) :
    edits.foldl (set l) heap (l.owner p) =
      (edits.reverse.lookup p).getD (heap (l.owner p)) := by
  induction edits generalizing heap with
  | nil => rfl
  | cons e es ih =>
    obtain ⟨q, a⟩ := e
    have named : q ∈ l.paths := ok _ List.mem_cons_self
    rw [List.foldl_cons, ih (fun v hv => ok v (List.mem_cons_of_mem _ hv)),
      List.reverse_cons, List.lookup_append]
    cases es.reverse.lookup p with
    | some => rfl
    | none =>
      by_cases eq : p = q
      · subst q; simp [set]
      · have apart : l.owner p ≠ l.owner q := fun h => eq ((own p active).2 _ named h)
        simp [set, apart, List.lookup_cons, beq_eq_false_iff_ne.mpr eq]

-- Two payloads suffice to witness any violation: write true once into
-- a false-filled store, then read a live address or a different path.
-- This is a characterization for *all* traces, not for one fixed grid.
theorem isolation_iff (l : Layout) :
    Private l ↔ ∀ (edits : Edits Bool) (heap : Nat → Bool), Allowed l edits →
      (∀ addr ∈ l.live, edits.foldl (set l) heap addr = heap addr) ∧
      ∀ p ∈ l.paths, edits.foldl (set l) heap (l.owner p) =
        (edits.reverse.lookup p).getD (heap (l.owner p)) := by
  constructor
  · intro own edits heap ok
    exact ⟨fun _ h => live_wrapper own ok heap h, fun _ h => local_value own ok heap h⟩
  intro all p hp
  have run := all [(p, true)] (fun _ => false) (by simpa [Allowed] using hp)
  constructor
  · intro hit
    have := run.1 _ hit
    simp [set] at this
  · intro q hq eq
    by_cases diff : p = q
    · exact diff
    have := run.2 _ hq
    simp [set, eq, List.lookup_cons, beq_eq_false_iff_ne.mpr (Ne.symm diff)] at this

-- Source addresses can repeat. Copy only the payload references,
-- then execute writes in the order the nested setters receive them.
-- Each logical slot agrees with its independent dictionary lookup.
theorem candidate_value (own : Private l) (ok : Allowed l edits)
    (unique : ParameterTable.Unique edits) (heap : Nat → A) (source : Path → Nat)
    (copied : ∀ q ∈ l.paths, heap (l.owner q) = heap (source q)) (active : p ∈ l.paths) :
    edits.foldl (set l) heap (l.owner p) = (edits.lookup p).getD (heap (source p)) := by
  rw [local_value own ok heap active,
    ← NestedParams.lookup_order unique (List.reverse_perm edits).symm, copied p active]

-- Restrict a candidate to the actual wrapper writes. Every supplied
-- replacement still resolves to the same payload in the complete row.
theorem routed_payload {s : NestedParams.Schema A M} {x : A} {row : Edits A}
    (unique : ParameterTable.Unique row) (valid : NestedParams.Valid s x row)
    (own : Private l) (ok : Allowed l edits) (fromRow : edits ⊆ row)
    (heap : Nat → A) (changed : p ∈ edits.map Prod.fst) :
    some (edits.foldl (set l) heap (l.owner p)) = NestedParams.route s x row p := by
  obtain ⟨⟨q, a⟩, hit, rfl⟩ := List.mem_map.mp changed
  have active := ok _ hit
  rw [local_value own ok heap active]
  cases eq : edits.reverse.lookup q with
  | none =>
    have impossible := List.lookup_eq_none_iff.mp eq _ (List.mem_reverse.mpr hit)
    simp at impossible
  | some b =>
    obtain ⟨before, after, found, _⟩ := List.lookup_eq_some_iff.mp eq
    have present : (q, b) ∈ edits := by
      apply List.mem_reverse.mp
      rw [found]
      simp
    exact (NestedParams.read_back unique valid (fromRow present)).symm

-- Before publishing a winner, another search may try any number of
-- candidates, including one that stops halfway through configuration.
-- Freshness is needed per attempt; their workspaces may be recycled.
def run (heap : Nat → A) (attempt : Layout × Edits A) :=
  attempt.2.foldl (set attempt.1) heap

theorem previous_fit (attempts : List (Layout × Edits A)) (heap : Nat → A) (addr : Nat)
    (isolated : ∀ a ∈ attempts, Private a.1 ∧ Allowed a.1 a.2 ∧ addr ∈ a.1.live) :
    attempts.foldl run heap addr = heap addr := by
  induction attempts generalizing heap with
  | nil => rfl
  | cons a more ih =>
    obtain ⟨own, ok, saved⟩ := isolated _ List.mem_cons_self
    rw [List.foldl_cons, ih _ (fun b hb => isolated b (List.mem_cons_of_mem _ hb))]
    exact live_wrapper own ok heap saved

end FrozenSlots
