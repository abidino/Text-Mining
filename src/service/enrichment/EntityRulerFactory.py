import spacy

from src.domain.enum import EntityType


# Curated gazetteer lists per entity type
ANNOTATION_TERMS = [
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

CONFIG_KEY_TERMS = [
    "spring.datasource.url", "spring.datasource.username", "spring.datasource.password",
    "spring.jpa.hibernate.ddl-auto", "spring.jpa.show-sql", "spring.jpa.properties",
    "spring.application.name", "spring.profiles.active", "spring.config.import",
    "server.port", "server.servlet.context-path",
    "spring.cloud.config.uri", "spring.cloud.gateway.routes",
    "management.endpoints.web.exposure.include",
    "spring.security.oauth2.client", "spring.security.user.name",
    "logging.level.root", "logging.file.name",
]

EXCEPTION_TERMS = [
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

DEPENDENCY_TERMS = [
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

CLASS_NAME_TERMS = [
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


class EntityRulerFactory:
    """Creates a spaCy NLP pipeline with a domain-specific EntityRuler."""

    @staticmethod
    def create() -> spacy.Language:
        nlp = spacy.blank("en")
        ruler = nlp.add_pipe("entity_ruler")

        patterns = []
        for term in ANNOTATION_TERMS:
            patterns.append({"label": EntityType.ANNOTATION.value, "pattern": term})
        for term in CONFIG_KEY_TERMS:
            patterns.append({"label": EntityType.CONFIG_KEY.value, "pattern": term})
        for term in EXCEPTION_TERMS:
            patterns.append({"label": EntityType.EXCEPTION.value, "pattern": term})
        for term in DEPENDENCY_TERMS:
            patterns.append({"label": EntityType.DEPENDENCY.value, "pattern": term})
        for term in CLASS_NAME_TERMS:
            patterns.append({"label": EntityType.CLASS_NAME.value, "pattern": term})

        ruler.add_patterns(patterns)
        return nlp
