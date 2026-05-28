"""
Aşama 1A: Asciidoc Parser
- .adoc dosyalarını okur
- Markup direktiflerini temizler (include::, xref::, ifdef::, endif::)
- Kod bloklarını ayrı entity olarak işaretler
- Metni 512 token'lık chunk'lara böler (heading-aware)
"""

import re
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class Chunk:
    id: str
    source_file: str
    source_project: str
    heading_hierarchy: list[str]
    text: str
    code_blocks: list[str]
    token_count: int
    heading_depth: int


# --- Regex patterns for Asciidoc cleanup ---
PATTERNS_TO_REMOVE = [
    r'include::[^\]]*\]',           # include:: directives
    r'ifdef::[^\]]*\]',             # ifdef conditionals
    r'ifndef::[^\]]*\]',            # ifndef conditionals  
    r'endif::[^\]]*\]',             # endif
    r'ifeval::[^\]]*\]',            # ifeval
    r'xref:[^\[]*\[[^\]]*\]',       # xref cross-references (keep link text?)
    r'\[\[.*?\]\]',                 # anchor IDs [[id]]
    r':!?[a-zA-Z_-]+!?:.*$',       # attribute definitions (multiline safe)
    r'^\[(?:NOTE|TIP|WARNING|IMPORTANT|CAUTION)\]', # admonition labels
    r'^\.\S+',                      # block titles starting with .
    r'^====*\s*$',                  # delimiter lines (====)
    r'^----*\s*$',                  # delimiter lines (----)
    r'^\*{4,}\s*$',                 # delimiter lines (****)
    r'^\|===.*$',                   # table delimiters
    r'^image::[^\]]*\]',            # image macros
    r'^video::[^\]]*\]',            # video macros
    r'^\[source[^\]]*\]',          # source block annotations (keep separately)
    r'^\[%.*?\]',                   # role/option blocks
    r'^\[#.*?\]',                   # ID assignments
]

HEADING_PATTERN = re.compile(r'^(={1,5})\s+(.+)$', re.MULTILINE)
CODE_BLOCK_PATTERN = re.compile(
    r'(?:^\[source[^\]]*\]\n)?^----\s*\n(.*?)^----\s*$',
    re.MULTILINE | re.DOTALL
)
INLINE_MARKUP = [
    (r'`([^`]+)`', r'\1'),          # inline code → keep text
    (r'\*\*([^*]+)\*\*', r'\1'),    # bold
    (r'\*([^*]+)\*', r'\1'),        # italic with *
    (r'_([^_]+)_', r'\1'),          # italic with _
    (r'<<([^,>]+)[^>]*>>', r'\1'),  # cross-ref <<target,text>>
    (r'link:[^\[]*\[([^\]]*)\]', r'\1'),  # link macro
    (r'https?://\S+\[([^\]]*)\]', r'\1'), # URL with display text
]


def estimate_tokens(text: str) -> int:
    """Rough token estimation (1 token ≈ 4 chars for English)."""
    return len(text) // 4


def extract_code_blocks(text: str) -> tuple[str, list[str]]:
    """Extract code blocks and return cleaned text + code blocks list."""
    code_blocks = []
    
    def replacer(match):
        code = match.group(1).strip()
        if code:
            code_blocks.append(code)
        return '\n'  # Replace code block with newline
    
    cleaned = CODE_BLOCK_PATTERN.sub(replacer, text)
    return cleaned, code_blocks


def clean_asciidoc(text: str) -> str:
    """Remove Asciidoc markup directives."""
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        skip = False
        for pattern in PATTERNS_TO_REMOVE:
            if re.match(pattern, line, re.MULTILINE):
                skip = True
                break
        if not skip:
            cleaned_lines.append(line)
    
    text = '\n'.join(cleaned_lines)
    
    # Clean inline markup
    for pattern, replacement in INLINE_MARKUP:
        text = re.sub(pattern, replacement, text)
    
    # Remove multiple blank lines
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()


def parse_headings(text: str) -> list[tuple[int, str, int]]:
    """Extract headings with their depth and position."""
    headings = []
    for match in HEADING_PATTERN.finditer(text):
        depth = len(match.group(1))
        title = match.group(2).strip()
        pos = match.start()
        headings.append((depth, title, pos))
    return headings


def split_by_headings(text: str) -> list[dict]:
    """Split text into sections based on headings."""
    headings = parse_headings(text)
    
    if not headings:
        # No headings — split by paragraphs directly
        return [{"hierarchy": [], "text": text, "depth": 0}]
    
    sections = []
    hierarchy = {}
    
    # Content before first heading
    first_heading_pos = headings[0][2]
    pre_content = text[:first_heading_pos].strip()
    if pre_content and len(pre_content) > 30:
        sections.append({"hierarchy": [], "text": pre_content, "depth": 0})
    
    for i, (depth, title, pos) in enumerate(headings):
        # Determine end position
        end_pos = headings[i + 1][2] if i + 1 < len(headings) else len(text)
        section_text = text[pos:end_pos]
        
        # Remove the heading line itself from the text
        section_text = HEADING_PATTERN.sub('', section_text, count=1).strip()
        
        # Update hierarchy
        hierarchy[depth] = title
        # Clear deeper levels
        for d in list(hierarchy.keys()):
            if d > depth:
                del hierarchy[d]
        
        current_hierarchy = [hierarchy[d] for d in sorted(hierarchy.keys())]
        
        if section_text:
            sections.append({
                "hierarchy": current_hierarchy.copy(),
                "text": section_text,
                "depth": depth
            })
    
    return sections


def chunk_text(text: str, max_tokens: int = 512) -> list[str]:
    """Split text into chunks of approximately max_tokens."""
    if estimate_tokens(text) <= max_tokens:
        return [text]
    
    # Split by paragraphs first
    paragraphs = re.split(r'\n\n+', text)
    chunks = []
    current_chunk = []
    current_tokens = 0
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        para_tokens = estimate_tokens(para)
        
        # If a single paragraph exceeds max_tokens, split by sentences
        if para_tokens > max_tokens:
            if current_chunk:
                chunks.append('\n\n'.join(current_chunk))
                current_chunk = []
                current_tokens = 0
            # Split long paragraph by sentences
            sentences = re.split(r'(?<=[.!?])\s+', para)
            sent_chunk = []
            sent_tokens = 0
            for sent in sentences:
                st = estimate_tokens(sent)
                if sent_tokens + st > max_tokens and sent_chunk:
                    chunks.append(' '.join(sent_chunk))
                    sent_chunk = [sent]
                    sent_tokens = st
                else:
                    sent_chunk.append(sent)
                    sent_tokens += st
            if sent_chunk:
                chunks.append(' '.join(sent_chunk))
            continue
        
        if current_tokens + para_tokens > max_tokens and current_chunk:
            chunks.append('\n\n'.join(current_chunk))
            current_chunk = [para]
            current_tokens = para_tokens
        else:
            current_chunk.append(para)
            current_tokens += para_tokens
    
    if current_chunk:
        chunks.append('\n\n'.join(current_chunk))
    
    return chunks if chunks else [text]


def process_file(filepath: Path, project_name: str) -> list[Chunk]:
    """Process a single .adoc file into chunks."""
    try:
        text = filepath.read_text(encoding='utf-8')
    except (UnicodeDecodeError, FileNotFoundError):
        return []
    
    # Skip very small files (nav files, includes-only)
    if len(text) < 100:
        return []
    
    # Extract code blocks before cleaning
    text_no_code, code_blocks = extract_code_blocks(text)
    
    # Clean markup
    cleaned = clean_asciidoc(text_no_code)
    
    # Split by headings
    sections = split_by_headings(cleaned)
    
    chunks = []
    file_relative = str(filepath.name)
    
    for sec_idx, section in enumerate(sections):
        section_text = section["text"]
        
        if not section_text.strip() or len(section_text.strip()) < 30:
            continue
        
        # Chunk the section if too long
        text_chunks = chunk_text(section_text, max_tokens=512)
        
        # Distribute code blocks to relevant chunks (simplified: attach to first chunk of section)
        section_code = []
        if sec_idx == 0:
            section_code = code_blocks  # Attach all code blocks to first section for now
        
        for chunk_idx, chunk_text_piece in enumerate(text_chunks):
            chunk_id = f"{project_name}__{filepath.stem}__s{sec_idx}_c{chunk_idx}"
            
            chunk = Chunk(
                id=chunk_id,
                source_file=file_relative,
                source_project=project_name,
                heading_hierarchy=section["hierarchy"],
                text=chunk_text_piece,
                code_blocks=section_code if chunk_idx == 0 else [],
                token_count=estimate_tokens(chunk_text_piece),
                heading_depth=section["depth"]
            )
            chunks.append(chunk)
    
    return chunks


def process_all_docs(data_dir: Path) -> list[Chunk]:
    """Process all .adoc files from all Spring projects."""
    all_chunks = []
    
    projects = {
        "spring-boot": data_dir / "spring-boot",
        "spring-data-jpa": data_dir / "spring-data-jpa",
        "spring-cloud-gateway": data_dir / "spring-cloud-gateway",
    }
    
    for project_name, project_dir in projects.items():
        adoc_files = list(project_dir.rglob("*.adoc"))
        print(f"[{project_name}] Found {len(adoc_files)} .adoc files")
        
        for filepath in adoc_files:
            chunks = process_file(filepath, project_name)
            all_chunks.extend(chunks)
    
    print(f"\nTotal chunks: {len(all_chunks)}")
    return all_chunks


def main():
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data" / "raw"
    output_dir = project_root / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process all docs
    chunks = process_all_docs(data_dir)
    
    # Save as JSON
    output_path = output_dir / "raw_chunks.json"
    chunks_data = [asdict(c) for c in chunks]
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(chunks_data, f, ensure_ascii=False, indent=2)
    
    print(f"\nSaved {len(chunks_data)} chunks to {output_path}")
    
    # Print statistics
    token_counts = [c.token_count for c in chunks]
    print(f"Token stats: min={min(token_counts)}, max={max(token_counts)}, "
          f"avg={sum(token_counts)//len(token_counts)}")
    
    projects_count = {}
    for c in chunks:
        projects_count[c.source_project] = projects_count.get(c.source_project, 0) + 1
    print(f"Per project: {projects_count}")


if __name__ == "__main__":
    main()
