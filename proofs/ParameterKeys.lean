import NestedParams

namespace ParameterKeys

open NestedParams (Path)

-- Zero denotes underscore; other characters are opaque. A name may
-- begin or end with one underscore but may not contain the separator.
abbrev Text := List Nat

def Clean : Text → Prop
  | [] => True
  | a :: xs => ¬(a = 0 ∧ xs.head? = some 0) ∧ Clean xs

def cut : Text → Text × Option Text
  | [] => ([], none)
  | a :: xs =>
    if a = 0 ∧ xs.head? = some 0 then ([], some xs.tail)
    else (a :: (cut xs).1, (cut xs).2)

def repair (names : List Text) : Text × Option Text → Text × Option Text
  | (name, some (0 :: rest)) =>
    if name ∉ names ∧ name ++ [0] ∈ names then (name ++ [0], some rest)
    else (name, some (0 :: rest))
  | pair => pair

def parts (names : List Text) (key : Text) := repair names (cut key)

variable {name : Text} {names : List Text}

theorem plain_key (clean : Clean name) (names : List Text) :
    parts names name = (name, none) := by
  have plain : cut name = (name, none) := by
    induction name with
    | nil => rfl
    | cons a xs ih =>
      rw [Clean] at clean
      rw [cut, ite_eq_right clean.1, ih clean.2]
  rw [parts, plain]
  rfl

-- The first pair either is the delimiter or overlaps its left edge.
-- The latter happens exactly at a trailing underscore.
theorem first_cut (clean : Clean name) (rest : Text) :
    cut (name ++ 0 :: 0 :: rest) =
      if name.getLast? = some 0 then (name.dropLast, some (0 :: rest))
      else (name, some rest) := by
  induction name with
  | nil => rfl
  | cons a xs ih =>
    rw [Clean] at clean
    cases xs with
    | nil => by_cases h : a = 0 <;> simp [cut, h]
    | cons b xs =>
      have ok : ¬(a = 0 ∧ ((b :: xs) ++ 0 :: 0 :: rest).head? = some 0) := clean.1
      rw [List.cons_append, cut, ite_eq_right ok, ih clean.2, List.getLast?_cons_cons,
        List.dropLast_cons_cons]
      split <;> rfl

-- If "a" and "a_" both exist, "a___b" keeps the first split ("a",
-- "_b"). A bare "a_" is still available for direct replacement.
theorem declared_prefix (clean : Clean name) (known : name ∈ names) (rest : Text) :
    parts names (name ++ 0 :: 0 :: rest) = (name, some rest) ↔
      (name.getLast? = some 0 → name.dropLast ∉ names) := by
  rw [parts, first_cut clean]
  by_cases last : name.getLast? = some 0
  · obtain ⟨front, rfl⟩ := List.getLast?_eq_some_iff.mp last
    have ne : front ≠ front ++ [0] := by
      intro eq
      have := congrArg List.length eq
      simp at this
    by_cases short : front ∈ names <;> simp [repair, short, known, ne]
  · rw [ite_eq_right last]
    cases rest with
    | nil => simp [repair, last]
    | cons a rest =>
      cases a <;> simp [repair, last, known]

def join (pair : Text × Option Text) : Text :=
  pair.1 ++ match pair.2 with
  | none => []
  | some rest => 0 :: 0 :: rest

-- Moving the boundary one position never loses a character, even for
-- invalid destinations, empty components or consecutive separators.
theorem key_recovery (names : List Text) (key : Text) :
    join (parts names key) = key := by
  have raw : join (cut key) = key := by
    induction key with
    | nil => rfl
    | cons a xs ih =>
      rw [cut]
      split
      · rename_i h
        obtain ⟨rfl, head⟩ := h
        obtain ⟨ys, rfl⟩ := List.head?_eq_some_iff.mp head
        rfl
      · exact congrArg (a :: ·) ih
  rw [parts]
  generalize cut key = t at raw ⊢
  obtain ⟨head, tail⟩ := t
  rw [← raw]
  cases tail with
  | none => rfl
  | some tail =>
    cases tail with
    | nil => rfl
    | cons a xs =>
      cases a with
      | zero => rw [repair]; split <;> simp [join]
      | succ => rfl

-- Each level can use its own declarations, for instance from the
-- replacement pipeline. `spell` assigns a spelling to each component ID.
def encode (spell : Nat → Text) : Path → Text
  | [] => []
  | [h] => spell h
  | h :: i :: tail => spell h ++ 0 :: 0 :: encode spell (i :: tail)

abbrev Schema := Path → List Text

inductive Parsed (spell : Nat → Text) : Schema → Text → Path → Prop where
  | leaf {s : Schema} {key h} (read : parts (s []) key = (spell h, none)) :
      Parsed spell s key [h]
  | step {s : Schema} {key h suffix i tail} (read : parts (s []) key = (spell h, some suffix))
      (more : Parsed spell (fun pre => s (h :: pre)) suffix (i :: tail)) :
      Parsed spell s key (h :: i :: tail)

-- Repeatedly splitting an exported key reaches the requested leaf when
-- each nonterminal prefix is declared and unshadowed at its own depth.
theorem exported_path (spell : Nat → Text) (schema : Schema) (path : Path)
    (nonempty : path ≠ [])
    (clear : ∀ i ∈ path, Clean (spell i))
    (heads : ∀ pre h i tail, path = pre ++ h :: i :: tail →
      spell h ∈ schema pre ∧ ((spell h).getLast? = some 0 → (spell h).dropLast ∉ schema pre)) :
    Parsed spell schema (encode spell path) path := by
  induction path generalizing schema with
  | nil => contradiction
  | cons h rest ih =>
    have clean := clear h List.mem_cons_self
    cases rest with
    | nil => exact .leaf (plain_key clean (schema []))
    | cons i tail =>
      obtain ⟨known, unshadowed⟩ := heads [] h i tail rfl
      rw [encode]
      refine .step ((declared_prefix clean known _).mpr unshadowed) ?_
      apply ih (fun pre => schema (h :: pre)) (by simp)
      · exact fun k hk => clear k (List.mem_cons_of_mem _ hk)
      · intro pre j k suffix eq
        exact heads (h :: pre) j k suffix (congrArg (h :: ·) eq)

theorem path_recovery {spell : Nat → Text} {s : Schema} {key : Text} {path : Path}
    (parsed : Parsed spell s key path) : encode spell path = key := by
  induction parsed with
  | @leaf s key h hit =>
    have back := key_recovery (s []) key
    simpa [hit, join, encode] using back
  | @step s key h suffix i tail hit _ ih =>
    rw [encode, ih]
    have back := key_recovery (s []) key
    rw [hit] at back
    exact back

-- Supplies the split-key hypothesis of NestedParams.recovered_routes
-- and winner_routes. Only the original full-key IDs must be distinct.
theorem distinct_paths (keys spell : Nat → Text) (split : Nat → Path) (s : Schema)
    (unique : ∀ i j, keys i = keys j → i = j)
    (parsed : ∀ i, Parsed spell s (keys i) (split i)) :
    ∀ i j, split i = split j → i = j := by
  intro i j eq
  apply unique
  rw [← path_recovery (parsed i), ← path_recovery (parsed j), eq]

end ParameterKeys
