"""
Aşama 1B: Domain-Aware NER Pipeline
- spaCy EntityRuler ile Spring-specific entity tespiti
- Entity types: ANNOTATION, CONFIG_KEY, CLASS_NAME, EXCEPTION, DEPENDENCY
- Her chunk'a entity bilgisi eklenir
- entity_density hesaplanır (Aşama 2 için kalite sinyali)
"""

import json
import re
from pathlib import Path
from collections import Counter

import spacy
from spacy.language import Language
from spacy.tokens import Span


def create_spring_ner_pipeline():
    """Create a spaCy pipeline with Spring-specific entity rules."""
    nlp = spacy.blank("en")
    
    # Add EntityRuler with regex patterns
    ruler = nlp.add_pipe("entity_ruler")
    
    patterns = []
    
    # ANNOTATION: @Something patterns
    # These are added via token patterns (spaCy EntityRuler supports regex via token patterns)
    annotation_examples = [
        "@Bean", "@Configuration", "@EnableAutoConfiguration", "@SpringBootApplication",
        "@RestController", "@Controller", "@Service", "@Repository", "@Component",
        "@Autowired", "@Value", "@Transactional", "@Entity", "@Table", "@Column",
        "@Id", "@GeneratedValue", "@ManyToOne", "@OneToMany", "@ManyToMany",
        "@OneToOne", "@JoinColumn", "@Query", "@Modifying", "@Param",
        "@RequestMapping", "@GetMapping", "@PostMapping", "@PutMapping", "@DeleteMapping",
        "@PathVariable", "@RequestBody", "@RequestParam", "@ResponseBody",
        "@EnableConfigServer", "@RefreshScope", "@LoadBalanced",
        "@CircuitBreaker", "@Retry", "@RateLimiter", "@Cacheable", "@CacheEvict",
        "@Async", "@Scheduled", "@EventListener", "@ConditionalOnProperty",
        "@ConditionalOnClass", "@ConditionalOnMissingBean", "@ConfigurationProperties",
        "@EnableWebSecurity", "@PreAuthorize", "@Secured", "@EnableMethodSecurity",
        "@Profile", "@Primary", "@Qualifier", "@Scope", "@Lazy",
        "@Valid", "@NotNull", "@NotBlank", "@Size", "@Min", "@Max",
        "@SpringBootTest", "@MockBean", "@DataJpaTest", "@WebMvcTest",
        "@Import", "@ComponentScan", "@PropertySource", "@EnableCaching",
    ]
    
    for ann in annotation_examples:
        patterns.append({"label": "ANNOTATION", "pattern": ann})
    
    # CONFIG_KEY: spring.something.property patterns
    config_examples = [
        "spring.datasource.url", "spring.datasource.username", "spring.datasource.password",
        "spring.jpa.hibernate.ddl-auto", "spring.jpa.show-sql", "spring.jpa.properties",
        "spring.application.name", "spring.profiles.active", "spring.config.import",
        "server.port", "server.servlet.context-path",
        "spring.cloud.config.uri", "spring.cloud.gateway.routes",
        "management.endpoints.web.exposure.include",
        "spring.security.oauth2.client", "spring.security.user.name",
        "logging.level.root", "logging.file.name",
    ]
    
    for cfg in config_examples:
        patterns.append({"label": "CONFIG_KEY", "pattern": cfg})
    
    # EXCEPTION: Common Spring exceptions
    exception_examples = [
        "LazyInitializationException", "DataIntegrityViolationException",
        "NoSuchBeanDefinitionException", "BeanCreationException",
        "HttpMessageNotReadableException", "MethodArgumentNotValidException",
        "AccessDeniedException", "AuthenticationException",
        "OptimisticLockingFailureException", "TransactionSystemException",
        "CircuitBreakerOpenException", "ResponseStatusException",
        "EntityNotFoundException", "ConstraintViolationException",
        "HttpClientErrorException", "HttpServerErrorException",
        "ResourceAccessException", "ConnectTimeoutException",
        "CannotAcquireLockException", "InvalidDataAccessApiUsageException",
        "UnsatisfiedDependencyException", "IllegalStateException",
        "NullPointerException", "ClassNotFoundException",
    ]
    
    for exc in exception_examples:
        patterns.append({"label": "EXCEPTION", "pattern": exc})
    
    # DEPENDENCY: spring-boot-starter-* patterns
    dep_examples = [
        "spring-boot-starter-web", "spring-boot-starter-data-jpa",
        "spring-boot-starter-security", "spring-boot-starter-test",
        "spring-boot-starter-actuator", "spring-boot-starter-cache",
        "spring-boot-starter-validation", "spring-boot-starter-oauth2-client",
        "spring-cloud-starter-config", "spring-cloud-starter-gateway",
        "spring-cloud-starter-netflix-eureka-client",
        "spring-boot-starter-amqp", "spring-boot-starter-webflux",
        "spring-boot-devtools", "spring-boot-starter-mail",
        "spring-boot-starter-thymeleaf", "spring-boot-starter-aop",
    ]
    
    for dep in dep_examples:
        patterns.append({"label": "DEPENDENCY", "pattern": dep})
    
    # CLASS_NAME: Common Spring class/interface names
    class_examples = [
        "JpaRepository", "CrudRepository", "PagingAndSortingRepository",
        "RestTemplate", "WebClient", "WebTestClient",
        "ApplicationContext", "BeanFactory", "Environment",
        "ResponseEntity", "HttpEntity", "RequestEntity",
        "DataSource", "EntityManager", "SessionFactory",
        "SecurityFilterChain", "AuthenticationManager",
        "RouteLocator", "GatewayFilter", "GlobalFilter",
        "CommandLineRunner", "ApplicationRunner",
        "ObjectMapper", "ModelMapper", "MapStruct",
        "Pageable", "Page", "Sort", "Specification",
        "HttpSecurity", "WebSecurityConfigurerAdapter",
        "UserDetailsService", "PasswordEncoder",
        "ConfigurableApplicationContext", "SpringApplication",
    ]
    
    for cls in class_examples:
        patterns.append({"label": "CLASS_NAME", "pattern": cls})
    
    ruler.add_patterns(patterns)
    return nlp


# Regex-based entity extraction (catches patterns not in gazetteer)
REGEX_PATTERNS = {
    "ANNOTATION": re.compile(r'@[A-Z][a-zA-Z]+(?:\([^)]*\))?'),
    "CONFIG_KEY": re.compile(r'(?:spring|server|management|logging)\.[a-z][a-z0-9._-]+'),
    "CLASS_NAME": re.compile(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+){1,}(?:Repository|Service|Controller|Factory|Builder|Handler|Adapter|Listener|Interceptor|Filter|Resolver|Converter|Mapper|Provider|Manager|Exception|Configuration|Properties|Client|Template|Processor)\b'),
    "EXCEPTION": re.compile(r'\b[A-Z][a-zA-Z]*Exception\b'),
    "DEPENDENCY": re.compile(r'spring-(?:boot|cloud|data|security)-[a-z-]+'),
}


def extract_entities_regex(text: str) -> list[dict]:
    """Extract entities using regex patterns (catches what EntityRuler misses)."""
    entities = []
    seen = set()
    
    for label, pattern in REGEX_PATTERNS.items():
        for match in pattern.finditer(text):
            entity_text = match.group()
            key = (label, entity_text, match.start())
            if key not in seen:
                seen.add(key)
                entities.append({
                    "text": entity_text,
                    "label": label,
                    "start": match.start(),
                    "end": match.end()
                })
    
    return entities


def process_chunks_with_ner(chunks: list[dict], nlp) -> list[dict]:
    """Add NER information to each chunk."""
    processed = []
    
    for i, chunk in enumerate(chunks):
        text = chunk["text"]
        
        # Skip extremely large chunks (parsing artifacts)
        if chunk["token_count"] > 2000:
            continue
        
        # spaCy EntityRuler
        doc = nlp(text)
        spacy_entities = [{"text": ent.text, "label": ent.label_, 
                          "start": ent.start_char, "end": ent.end_char} 
                         for ent in doc.ents]
        
        # Regex-based entities (complementary)
        regex_entities = extract_entities_regex(text)
        
        # Merge (deduplicate by position)
        all_entities = spacy_entities.copy()
        spacy_spans = {(e["start"], e["end"]) for e in spacy_entities}
        for ent in regex_entities:
            if (ent["start"], ent["end"]) not in spacy_spans:
                all_entities.append(ent)
        
        # Calculate entity density (entities per 100 tokens)
        token_count = max(chunk["token_count"], 1)
        entity_density = len(all_entities) / (token_count / 100)
        
        # Entity type distribution
        type_counts = Counter(e["label"] for e in all_entities)
        
        # Enriched chunk
        enriched = chunk.copy()
        enriched["entities"] = all_entities
        enriched["entity_count"] = len(all_entities)
        enriched["entity_density"] = round(entity_density, 3)
        enriched["entity_types"] = dict(type_counts)
        
        processed.append(enriched)
        
        if (i + 1) % 500 == 0:
            print(f"  Processed {i + 1}/{len(chunks)} chunks...")
    
    return processed


def print_stats(chunks: list[dict]):
    """Print NER statistics."""
    total_entities = sum(c["entity_count"] for c in chunks)
    avg_density = sum(c["entity_density"] for c in chunks) / len(chunks)
    
    # Overall type distribution
    type_totals = Counter()
    for c in chunks:
        for label, count in c["entity_types"].items():
            type_totals[label] += count
    
    print(f"\n{'='*60}")
    print(f"NER Pipeline Results")
    print(f"{'='*60}")
    print(f"Total chunks processed: {len(chunks)}")
    print(f"Total entities found: {total_entities}")
    print(f"Average entity density: {avg_density:.2f} entities/100 tokens")
    print(f"\nEntity type distribution:")
    for label, count in type_totals.most_common():
        print(f"  {label:15s}: {count:>5d} ({count/total_entities*100:.1f}%)")
    
    # Density distribution
    densities = [c["entity_density"] for c in chunks]
    densities.sort()
    print(f"\nEntity density percentiles:")
    print(f"  10th: {densities[len(densities)//10]:.2f}")
    print(f"  25th: {densities[len(densities)//4]:.2f}")
    print(f"  50th: {densities[len(densities)//2]:.2f}")
    print(f"  75th: {densities[3*len(densities)//4]:.2f}")
    print(f"  90th: {densities[9*len(densities)//10]:.2f}")


def main():
    project_root = Path(__file__).parent.parent
    input_path = project_root / "data" / "processed" / "raw_chunks.json"
    output_path = project_root / "data" / "processed" / "chunks_with_entities.json"
    
    # Load chunks
    print("Loading raw chunks...")
    with open(input_path) as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks")
    
    # Create NER pipeline
    print("Creating NER pipeline...")
    nlp = create_spring_ner_pipeline()
    
    # Process
    print("Running NER extraction...")
    processed = process_chunks_with_ner(chunks, nlp)
    
    # Save
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(processed, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {len(processed)} enriched chunks to {output_path}")
    
    # Print stats
    print_stats(processed)


if __name__ == "__main__":
    main()
