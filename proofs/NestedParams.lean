import ParameterTable

namespace NestedParams

open ParameterTable (Unique binding)

-- Keys are already split at the double underscores. A is a configuration
-- value (possibly an estimator or a whole list), not a fitted object. A
-- path observes the selected template before configuring its descendants.
-- Siblings have independent settings. Custom setters and aliasing mutable
-- objects across names need separate implementation checks.
abbrev Path := List Nat
abbrev Edits (A : Type) := List (Path × A)
abbrev Slots (A M : Type) := List (Nat × A × M)

variable {A B M : Type} {edits other : Edits A} {k j : Nat} {v : A}

-- The bucket for head k receives only proper descendants. Replacing
-- the head itself does not send an empty parameter name to its setter.
def below (edits : Edits A) (k : Nat) : Edits A :=
  edits.filterMap fun
    | (h :: i :: rest, value) => if k = h then some (i :: rest, value) else none
    | _ => none

theorem nested_lookup (edits : Edits A) (k : Nat) (tail : Path) :
    (below edits k).lookup tail =
      if tail = [] then none else edits.lookup (k :: tail) := by
  induction edits with
  | nil => simp [below]
  | cons p rest ih =>
    obtain ⟨path, x⟩ := p
    rw [below] at ih
    rw [below, List.filterMap_cons]
    cases path with
    | nil => simpa [List.lookup_cons] using ih
    | cons h suffix =>
      cases suffix with
      | nil =>
        cases tail <;> simpa [List.lookup_cons] using ih
      | cons i is =>
        by_cases same : k = h
        · subst h
          cases tail with
          | nil => simpa [List.lookup_cons] using ih
          | cons j js =>
            simp only [List.cons_ne_nil, ↓reduceIte] at ih
            simp [List.lookup_cons, ih]
        · simpa [List.lookup_cons, same, beq_eq_false_iff_ne.mpr same] using ih

theorem nested_binding (unique : Unique edits) (k i : Nat) (tail : Path) (v : A) :
    (below edits k).lookup (i :: tail) = some v ↔ (k :: i :: tail, v) ∈ edits := by
  simp [nested_lookup, binding unique]

-- A slot's metadata includes e.g. a ColumnTransformer selector. A batch
-- replacement walks the declared order, not the order of the dictionary.
def change (edits : Edits A) (slot : Nat × A × M) :=
  (slot.1, (edits.lookup [slot.1]).getD slot.2.1, slot.2.2)

def install (edits : Edits A) (slots : Slots A M) := slots.map (change edits)

theorem slot_layout (edits : Edits A) (slots : Slots A M) :
    (install edits slots).map (fun p => (p.1, p.2.2)) =
      slots.map (fun p => (p.1, p.2.2)) := by
  rw [install, List.map_map]
  rfl

theorem slot_at (edits : Edits A) {slots : Slots A M} {tag : M}
    (hit : slots[j]? = some (k, v, tag)) :
    (install edits slots)[j]? = some (k, (edits.lookup [k]).getD v, tag) := by
  rw [install, List.getElem?_map, hit]
  rfl

theorem installed_lookup (edits : Edits A) (slots : Slots A M) (k : Nat) :
    (install edits slots).lookup k = (slots.lookup k).map
      (fun p => ((edits.lookup [k]).getD p.1, p.2)) := by
  induction slots with
  | nil => rfl
  | cons p slots ih =>
    obtain ⟨h, x, tag⟩ := p
    by_cases same : k = h
    · subst h; simp [install, change]
    · simpa [install, change, List.lookup_cons, beq_eq_false_iff_ne.mpr same] using ih

theorem named_replacement {slots : Slots A M} {tag : M}
    (unique : Unique slots) (declared : (k, v, tag) ∈ slots) (edits : Edits A) :
    (install edits slots).lookup k = some ((edits.lookup [k]).getD v, tag) := by
  rw [installed_lookup, (binding unique _ _).mpr declared]
  rfl

-- Only a designated constructor field introduces sibling names. An
-- ordinary list of category pairs must not become an editable layout.
-- The slots supplied for a valid layout have distinct names disjoint
-- from the constructor fields. A scalar or disabled step has no fields.
structure Schema (A M : Type) where
  fields : A → List Nat
  initial : A → Nat → A
  collection : A → Option Nat
  slots : A → Slots A M

def layout (s : Schema A M) (x : A) (read : Nat → Option A) : Slots A M :=
  match s.collection x with
  | none => []
  | some field => s.slots ((read field).getD (s.initial x field))

def child (s : Schema A M) (x : A) (edits : Edits A) (k : Nat) : Option A :=
  if k ∈ s.fields x then some ((edits.lookup [k]).getD (s.initial x k))
  else ((install edits (layout s x fun h => edits.lookup [h])).lookup k).map Prod.fst

variable {s : Schema A M} {x : A}

theorem opaque_values (none : s.collection x = Option.none)
    (unknown : k ∉ s.fields x) (edits : Edits A) : child s x edits k = Option.none := by
  simp [child, unknown, layout, none, install]

theorem replacement_layout {collection : Nat} {replacement : A}
    (field : s.collection x = some collection)
    (supplied : edits.lookup [collection] = some replacement) (member : k ∉ s.fields x) :
    child s x edits k = ((s.slots replacement).lookup k).map
      (fun p => (edits.lookup [k]).getD p.1) := by
  simp [child, member, layout, field, supplied, installed_lookup, Option.map_map, Function.comp_def]

-- A member update cannot revive an old name absent from the new list.
theorem removed_member {collection : Nat} {replacement : A}
    (field : s.collection x = some collection)
    (supplied : edits.lookup [collection] = some replacement) (member : k ∉ s.fields x)
    (missing : (s.slots replacement).lookup k = none) : child s x edits k = none := by
  rw [replacement_layout field supplied member, missing]
  rfl

def route (s : Schema A M) (x : A) (edits : Edits A) : Path → Option A
  | [] => some x
  | h :: tail => (child s x edits h).bind fun next => route s next (below edits h) tail

theorem replaced_subtree {collection : Nat} {replacement : A} {old : A} {tag : M}
    (field : s.collection x = some collection)
    (supplied : edits.lookup [collection] = some replacement) (member : k ∉ s.fields x)
    (present : (s.slots replacement).lookup k = some (old, tag))
    (updated : edits.lookup [k] = some v) (tail : Path) :
    route s x edits (k :: tail) = route s v (below edits k) tail := by
  rw [route, replacement_layout field supplied member, present]
  simp [updated]

-- A separate reader follows one path in the original flat dictionary.
-- At every step it checks for a collection replacement at the current
-- prefix, looks up the requested name *before* patching any slot, and
-- only then applies the value at the requested full key.
def resolve (s : Schema A M) (x : A) (read : Nat → Option A) (k : Nat) : Option A :=
  let old := if k ∈ s.fields x then some (s.initial x k)
             else ((layout s x read).lookup k).map Prod.fst
  old.map fun a => (read k).getD a

theorem child_resolution (s : Schema A M) (x : A) (edits : Edits A) (k : Nat) :
    child s x edits k = resolve s x (fun h => edits.lookup [h]) k := by
  simp only [child, resolve, installed_lookup, Option.map_map]
  split
  · rfl
  · rw [Option.map_map]; rfl

def direct (s : Schema A M) (all : Path → Option A) (pre : Path) (x : A) : Path → Option A
  | [] => some x
  | h :: tail =>
    (resolve s x (fun name => all (pre ++ [name])) h).bind fun next =>
      direct s all (pre ++ [h]) next tail

theorem path_resolution (s : Schema A M) (x : A) (edits : Edits A) (path : Path) :
    route s x edits path = direct s (fun p => edits.lookup p) [] x path := by
  have walk (pre : Path) (node : A) (localEdits : Edits A)
      (agree : ∀ k tail, localEdits.lookup (k :: tail) = edits.lookup (pre ++ k :: tail)) :
      route s node localEdits path = direct s (fun p => edits.lookup p) pre node path := by
    induction path generalizing pre node localEdits with
    | nil => rfl
    | cons h tail ih =>
      rw [route, direct, child_resolution, funext (fun name => agree name [])]
      apply Option.bind_congr
      intro next _
      apply ih
      intro k suffix
      simp [nested_lookup, agree, List.append_assoc]
  exact walk [] x edits (fun _ _ => rfl)

theorem applied_setting (s : Schema A M) (x : A) (path : Path)
    (nonempty : path ≠ []) (specified : edits.lookup path = some v)
    (valid : (route s x edits path).isSome) : route s x edits path = some v := by
  induction path generalizing x edits with
  | nil => contradiction
  | cons h tail ih =>
    rw [route] at valid ⊢
    cases tail with
    | nil =>
      rw [child_resolution, resolve] at valid ⊢
      simp only [specified, Option.getD_some, route] at valid ⊢
      by_cases declared : h ∈ s.fields x
      · rw [ite_eq_left declared]; rfl
      · rw [ite_eq_right declared] at valid ⊢
        cases eq : (layout s x fun k => edits.lookup [k]).lookup h with
        | none => simp [eq] at valid
        | some => rfl
    | cons i rest =>
      cases hit : child s x edits h with
      | none => simp [hit] at valid
      | some next =>
        refine ih next (by simp) (by simpa [nested_lookup] using specified) ?_
        simpa [hit] using valid

-- For a valid dictionary every supplied path reaches a destination. This
-- checks routing, not e.g. the admissible range of a solver parameter.
def Valid (s : Schema A M) (x : A) (edits : Edits A) :=
  ∀ p ∈ edits, p.1 ≠ [] ∧ (route s x edits p.1).isSome

theorem read_back (unique : Unique edits) (valid : Valid s x edits)
    {path : Path} (present : (path, v) ∈ edits) :
    route s x edits path = some v := by
  obtain ⟨existsPath, hit⟩ := valid _ present
  exact applied_setting s x path existsPath ((binding unique _ _).mpr present) hit

theorem lookup_order (unique : Unique edits) (perm : edits.Perm other) (path : Path) :
    edits.lookup path = other.lookup path := by
  have distinct : Unique other := (perm.map Prod.fst).nodup unique
  apply Option.ext
  intro v
  rw [binding unique, binding distinct, perm.mem_iff]

-- In particular this relates ascending grid keys to the reverse keys
-- emitted by mixed-radix decoding. It also covers missing destinations.
theorem route_order (s : Schema A M) (x : A) (unique : Unique edits) (perm : edits.Perm other) :
    route s x edits = route s x other := by
  funext path
  rw [path_resolution, path_resolution, funext (lookup_order unique perm)]

theorem valid_order (s : Schema A M) (x : A) (unique : Unique edits) (perm : edits.Perm other) :
    Valid s x edits ↔ Valid s x other := by
  unfold Valid
  simp only [perm.mem_iff, route_order s x unique perm]

-- An unrelated member's edits can never affect this subtree. A change
-- to the whole list, however, may replace even a member not named by
-- any edit. Check the list key as well as the selected head.
theorem independent_branch (s : Schema A M) (x : A) (h : Nat) (tail : Path)
    (same : ∀ suffix, edits.lookup (h :: suffix) = other.lookup (h :: suffix))
    (container : ∀ c, s.collection x = some c → edits.lookup [c] = other.lookup [c]) :
    route s x edits (h :: tail) = route s x other (h :: tail) := by
  have slots : layout s x (fun k => edits.lookup [k]) = layout s x (fun k => other.lookup [k]) := by
    unfold layout
    cases eq : s.collection x with
    | none => rfl
    | some c => simp only [container c eq]
  rw [route, route, child_resolution, child_resolution]
  simp only [resolve, slots, same]
  apply Option.bind_congr
  intro node _
  have agree (p : Path) : (below edits h).lookup p = (below other h).lookup p := by
    simp only [nested_lookup, same]
  rw [path_resolution, path_resolution, funext agree]

-- Reconstructing a masked search row may change its insertion order.
-- Keep the original name identity while parsing the paths, including
-- through an optional enclosing pipeline.
open ParameterTable (Row Faithful columns keys recover)

def parse (split : Nat → Path) (row : Row A) : Edits A :=
  row.map fun p => (split p.1, p.2)

theorem parsed_keys (split : Nat → Path) (distinct : ∀ i j, split i = split j → i = j)
    {row : Row A} (ok : Unique row) : Unique (parse split row) := by
  rw [Unique, parse, List.map_map]
  have sep : ((row.map Prod.fst).map split).Nodup :=
    List.Pairwise.map split (fun a b ne eq => ne (distinct a b eq)) ok
  rw [List.map_map] at sep
  exact sep

variable {rows : List (Row A)} {pack : Nat → A → B} {back : Nat → B → A}

theorem recovered_routes (s : Schema A M) (x : A) (split : Nat → Path)
    (distinct : ∀ i j, split i = split j → i = j)
    {row : Row A} (hit : rows[j]? = some row) (ok : Unique row)
    (roundtrip : Faithful rows pack back) (init : Nat → Nat → B) :
    let saved := recover (keys rows) (columns rows pack init) back j
    route s x (parse split saved) = route s x (parse split row) ∧
      (Valid s x (parse split saved) ↔ Valid s x (parse split row)) := by
  intro saved
  have perm : (parse split row).Perm (parse split saved) :=
    (ParameterTable.recover_row hit ok roundtrip init).symm.map _
  have unique := parsed_keys split distinct ok
  exact ⟨(route_order s x unique perm).symm, (valid_order s x unique perm).symm⟩

-- Index, score and every nested destination belong to the same first
-- winning row. This does not assume distinct parameter values or scores.
theorem winner_routes (s : Schema A M) (x : A) (split : Nat → Path)
    (distinct : ∀ i j, split i = split j → i = j)
    (means : Nat → Option Nat) (order : List Nat)
    (stable : SearchRanks.Stable (SearchRanks.key means) rows.length order)
    (positive : 0 < rows.length) (unique : ∀ row ∈ rows, Unique row)
    (roundtrip : Faithful rows pack back) (init : Nat → Nat → B) (ranks : Nat → Nat) :
    let rank := SearchRanks.table (SearchRanks.key means) order ranks
    ∃ j row, SearchRanks.result rows means order = some (j, row, means j) ∧
      rank j = 1 ∧ (∀ i < j, 1 < rank i) ∧
      route s x (parse split (recover (keys rows) (columns rows pack init) back j)) =
        route s x (parse split row) := by
  obtain ⟨j, row, result, hit, first, earlier⟩ :=
    SearchRanks.refit_row rows means order stable positive ranks
  exact ⟨j, row, result, first, earlier, (recovered_routes s x split distinct hit
    (unique row (List.mem_of_getElem? hit)) roundtrip init).1⟩

end NestedParams
