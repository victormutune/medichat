# metta.py
import os
import re

try:
    from hyperon import MeTTa, Atom  # type: ignore
    _HYPERON_AVAILABLE = True
except Exception:
    MeTTa = None  # type: ignore
    Atom = None  # type: ignore
    _HYPERON_AVAILABLE = False


class MeTTaEngine:
    def __init__(self, metta_file="metta_kb/medical.metta"):
        self.metta_file = metta_file
        # If Hyperon is available, use the full MeTTa engine
        if _HYPERON_AVAILABLE:
            self.metta = MeTTa()
            self._mode = "hyperon"
            self._load_with_hyperon(metta_file)
        else:
            # Lightweight fallback: parse known relations into Python sets
            self._mode = "fallback"
            self.metta = None
            self.causes = {}
            self.symptom = {}
            self.treatment = {}
            self.prevention = {}
            self.risk = {}
            self.subtype = {}
            self.impacts = {}
            self._load_with_fallback(metta_file)

    def _load_with_hyperon(self, filepath):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"MeTTa file not found: {filepath}")

        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()

        lines = [line.split(';')[0].strip() for line in content.splitlines()]
        text = ' '.join(lines)

        i = 0
        parsed_expressions = []

        while i < len(text):
            if text[i].isspace():
                i += 1
                continue
            if text[i] == '(':
                start = i
                depth = 0
                for j in range(i, len(text)):
                    if text[j] == '(': depth += 1
                    elif text[j] == ')': depth -= 1
                    if depth == 0:
                        expr = text[start:j+1]
                        try:
                            atom = self.metta.parse_single(expr)
                            self.metta.space().add_atom(atom)
                            parsed_expressions.append(expr)
                        except Exception as e:
                            print(f"Error parsing: {expr[:60]}...")
                            print(f"Error: {e}")
                        i = j + 1
                        break
                else:
                    print("Unbalanced parentheses in expression starting at:", text[i:i+50])
                    break
            else:
                i += 1

        print(f"\n✅ Loaded {len(parsed_expressions)} expressions (hyperon mode).\n")

    def _load_with_fallback(self, filepath):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"MeTTa file not found: {filepath}")

        def add_to(mapping, key, value):
            mapping.setdefault(key, set()).add(value)

        with open(filepath, 'r', encoding='utf-8') as f:
            for raw_line in f:
                line = raw_line.split(';')[0].strip()
                if not line or not line.startswith('(') or not line.endswith(')'):
                    continue
                # Tokenize simple forms like: (causes A B)
                try:
                    tokens = re.findall(r'\(|\)|"[^"]*"|[^\s()]+', line)
                    if len(tokens) < 4:
                        continue
                    relation = tokens[1]
                    # For strings wrapped in quotes, keep as a single token
                    args = [t.strip('"') for t in tokens[2:-1]]
                    if relation == 'causes' and len(args) == 2:
                        add_to(self.causes, args[1], args[0])  # map symptom -> set(causes)
                    elif relation == 'symptom' and len(args) == 2:
                        add_to(self.symptom, args[0], args[1])  # condition -> set(symptoms)
                    elif relation == 'treatment' and len(args) == 2:
                        add_to(self.treatment, args[0], args[1])
                    elif relation == 'prevention' and len(args) == 2:
                        add_to(self.prevention, args[0], args[1])
                    elif relation == 'risk' and len(args) == 2:
                        add_to(self.risk, args[0], args[1])
                    elif relation == 'subtype' and len(args) == 2:
                        add_to(self.subtype, args[0], args[1])
                    elif relation == 'impacts' and len(args) == 2:
                        add_to(self.impacts, args[1], args[0])  # map condition <- AirPollution
                except Exception:
                    continue

        print("\n✅ Loaded knowledge (fallback mode).\n")

    def query(self, expression):
        if self._mode == "hyperon":
            try:
                result = self.metta.run(f"!({expression})")
                strings = []
                for atom in result:
                    s = str(atom)
                    if s.startswith('[') and ',' in s:
                        items = re.findall(r'\w+', s)
                        strings.extend(items)
                    elif s != expression and not s.startswith('('):
                        strings.append(s.strip())
                return strings if strings else [f"No result for {expression}"]
            except Exception as e:
                print(f"Query error: {e}")
                return [f"Error: {e}"]

        # Fallback mode: parse simple function calls
        expr = expression.strip()
        m = re.match(r'^\((\w+)(?:\s+([^)\s]+))?(?:\s+([^)\s]+))?\)$', expr)
        if not m:
            return [f"Error: Unsupported expression {expression}"]
        func, arg1, arg2 = m.group(1), m.group(2), m.group(3)

        if func == 'getCauses' and arg1:
            return sorted(self.causes.get(arg1, set())) or [f"No result for {expression}"]
        if func == 'getSymptoms' and arg1:
            return sorted(self.symptom.get(arg1, set())) or [f"No result for {expression}"]
        if func == 'getTreatment' and arg1:
            return sorted(self.treatment.get(arg1, set())) or [f"No result for {expression}"]
        if func == 'getPrevention' and arg1:
            return sorted(self.prevention.get(arg1, set())) or [f"No result for {expression}"]

        if func == 'explain-cause' and arg1 and arg2:
            if arg1 in self.causes.get(arg2, set()):
                return [
                    f"I know {arg1} causes {arg2} because it appears in the medical knowledge base."
                ]
            return [f"No result for {expression}"]

        return [f"Error: Unsupported function {func}"]

    def add_knowledge(self, fact):
        if self._mode == "hyperon":
            try:
                atom = self.metta.parse_single(fact)
                self.metta.space().add_atom(atom)
                return f"Learned: {fact}"
            except Exception as e:
                return f"Failed to learn: {e}"

        # Fallback: accept simple forms like (causes A B)
        try:
            tokens = re.findall(r'\(|\)|"[^"]*"|[^\s()]+', fact.strip())
            if len(tokens) < 4:
                return "Failed to learn: invalid fact"
            relation = tokens[1]
            args = [t.strip('"') for t in tokens[2:-1]]
            if relation == 'causes' and len(args) == 2:
                self.causes.setdefault(args[1], set()).add(args[0])
            elif relation == 'symptom' and len(args) == 2:
                self.symptom.setdefault(args[0], set()).add(args[1])
            elif relation == 'treatment' and len(args) == 2:
                self.treatment.setdefault(args[0], set()).add(args[1])
            elif relation == 'prevention' and len(args) == 2:
                self.prevention.setdefault(args[0], set()).add(args[1])
            else:
                return "Failed to learn: unsupported relation in fallback mode"
            return f"Learned: {fact}"
        except Exception as e:
            return f"Failed to learn: {e}"