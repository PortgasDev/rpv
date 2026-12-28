"""Turns the player's own ASS icon paths (ui/icons.rs) into one SVG sprite for the mock-ups."""
import re, sys
src = open(sys.argv[1]).read()
out = ['<svg xmlns="http://www.w3.org/2000/svg" width="0" height="0" style="position:absolute">']
names = []
for m in re.finditer(r'pub const (\w+): &str\s*=\s*"((?:[^"\\]|\\.|\\\n)*)"', src):
    name, body = m.group(1).lower().replace('_', '-'), re.sub(r'\\\s*\n\s*', '', m.group(2))
    path = re.sub(r'\bm\b', 'M', re.sub(r'\bl\b', 'L', re.sub(r'\bb\b', 'C', body)))
    out.append(f'<symbol id="{name}" viewBox="0 0 48 48"><path d="{path}"/></symbol>')
    names.append(name)
out.append('</svg>')
assert len(names) >= 20 and not re.search(r' d="[^"]*[mlb]', '\n'.join(out)), names
open(sys.argv[2], 'w').write('\n'.join(out))
print(len(names), ' '.join(names))
