"""Remove personal details from free text.

Interview posts name people: "the interviewer, Rahul Sharma, asked...",
"my friend Priya told me", a recruiter's email, a WhatsApp number in a
"ping me" sign-off. None of it is needed to learn what a company asks, and
storing it would make the site a searchable index of named private
individuals, so it is stripped here, before anything is written to
`data/clean/` or sent to an LLM.

`mask_text` is a **pure function**: it takes a string and returns a string.
It never reads or writes a data file, logs nothing and keeps no per-call
state, because the resume features (#24) reuse it on text that must stay in
memory only (CLAUDE.md rule 6). The one thing it does touch on disk is the
spaCy model, loaded lazily and cached in this module so a batch of thousands
of posts pays that cost once.

What is replaced, in this order:

1. `[EMAIL]` - addresses. First, so the URL pass cannot eat an address'
   domain and leave the local part behind.
2. `[URL]` - links, with or without a scheme.
3. `[PHONE]` - phone numbers.
4. `[NAME]` - spaCy `en_core_web_sm` PERSON entities.

Regexes run before the model because they are exact: a match *is* an
address or a number. The PERSON model is the opposite - it guesses, and on
this corpus it guesses wrong in a very specific way, tagging the words these
posts are made of: employers ("Deloitte asked me..."), technologies
("Spring Boot was discussed") and algorithms ("I used Kadane's algorithm").
Masking those would destroy exactly the content the site exists to show, so
every candidate entity is checked against `ALLOWLIST` and kept if it names
something that is not a person.

The allowlist lives in this module rather than in `config/*.yaml` because
those files do not exist yet (issue #10 adds them). When they do, the loader
in `core/aliases.py` should be consulted *in addition* to this list: the
config files are about normalising names that are already known to be
companies, while this list is about everything the NER model mistakes for a
person, which is a different and larger set.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:  # pragma: no cover - import only for type checking
    from spacy.language import Language

#: Name of the spaCy pipeline used for PERSON detection. The small English
#: model is enough: it is CPU-only and fast over thousands of posts, and the
#: larger models find the same obvious "Firstname Lastname" mentions.
SPACY_MODEL: Final[str] = "en_core_web_sm"

#: Pipeline components that are loaded but never used here. Dropping them
#: roughly halves the per-post cost; `tok2vec` stays because `ner` needs it.
_UNUSED_COMPONENTS: Final[tuple[str, ...]] = ("parser", "tagger", "lemmatizer", "attribute_ruler")

EMAIL_TAG: Final[str] = "[EMAIL]"
URL_TAG: Final[str] = "[URL]"
PHONE_TAG: Final[str] = "[PHONE]"
NAME_TAG: Final[str] = "[NAME]"

#: The tags this module writes. They are checked against entity text so that
#: masking already-masked text changes nothing (the step is re-runnable, and
#: spaCy does sometimes tag a bare "NAME" inside brackets as a PERSON).
_TAG_WORDS: Final[frozenset[str]] = frozenset({"email", "url", "phone", "name"})

# --------------------------------------------------------------------------
# Regexes
# --------------------------------------------------------------------------

#: An address needs a local part, so this cannot match a Java annotation
#: (`@Override`), a CSS at-rule (`@media`) or a social handle (`@Amazon`):
#: all three have nothing before the `@`.
_EMAIL: Final[re.Pattern[str]] = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+",
)

#: Schemed and `www.` links, then bare domains. The bare-domain case is
#: limited to a fixed list of suffixes rather than `\w+\.\w+`, because posts
#: are full of unspaced sentence ends ("round 2.Then I was asked") that a
#: generic pattern would swallow.
_URL: Final[re.Pattern[str]] = re.compile(
    r"""(?:
        [A-Za-z][A-Za-z0-9+.-]*://\S+        # https://..., ftp://...
      | www\.\S+                              # www.geeksforgeeks.org/...
      | \b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*   # leetcode.com/problems/...
        \.(?:com|org|net|io|in|co|edu|gov|dev|ai|app|me|info|biz|xyz|us|uk|tech)
        \b(?:/\S*)?
    )""",
    re.VERBOSE | re.IGNORECASE,
)

#: Phone numbers, kept deliberately narrow: these posts are full of numbers
#: that must survive ("12 LPA", "Round 2", "2025", "LeetCode 1143"), so only
#: shapes that cannot plausibly be anything else are matched - a full Indian
#: mobile (10 digits starting 6-9, the only digits an Indian number can start
#: with), or a separated international/US number. `(?<!\d)`/`(?!\d)` stop a
#: match inside a longer run of digits.
_PHONE: Final[re.Pattern[str]] = re.compile(
    r"""(?<!\d)(?:
        (?:\+?91[\s.-]?)?[6-9]\d{9}            # 9876543210, +91 9876543210
      | \+\d{1,3}[\s.-]\d{2,5}(?:[\s.-]\d{2,5}){1,3}   # +1 415 555 0132
      | \(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4}      # (415) 555-0132
      | \b\d{3}[\s.-]\d{3}[\s.-]\d{4}\b        # 415-555-0132
    )(?!\d)""",
    re.VERBOSE,
)

#: True when the character before an entity makes it an annotation, at-rule
#: or handle (`@Override`, `@media`, `@Amazon`) rather than a person.
_AT_PREFIXED: Final[frozenset[str]] = frozenset({"@"})

# --------------------------------------------------------------------------
# Allowlist: things the PERSON model mistakes for people
# --------------------------------------------------------------------------

#: Employers named in the corpus. Not exhaustive and not meant to be - it
#: covers the names spaCy actually tags as PERSON, which are the ones that
#: read like surnames ("Deloitte", "Infosys") rather than the ones that read
#: like words ("Microsoft", "Flipkart").
_COMPANIES: Final[frozenset[str]] = frozenset(
    {
        "accenture", "adobe", "airtel", "amazon", "amdocs", "american express", "amex",
        "codechef", "codeforces", "coursera", "geeksforgeeks", "geekforgeeks", "gfg",
        "hackerearth", "hackerrank", "interviewbit", "leetcode", "linkedin", "naukri",
        "striver", "superset", "udemy", "unstop", "youtube",
        "arcesium", "atlassian", "bajaj", "barclays", "bny mellon", "bosch", "capgemini",
        "cisco", "citi", "citibank", "cognizant", "commvault", "dell", "deloitte",
        "deutsche bank", "de shaw", "d e shaw", "directi", "dxc", "epam", "ericsson",
        "ey", "freshworks", "fidelity", "flipkart", "fractal", "ge", "genpact", "goldman",
        "goldman sachs", "google", "grofers", "groww", "hcl", "hexaware", "honeywell",
        "hsbc", "ibm", "icici", "ihs markit", "infosys", "intuit", "jaguar", "jpmorgan",
        "jp morgan", "juspay", "kpmg", "lti", "ltimindtree", "mastercard", "mathworks",
        "mckinsey", "mercedes", "micron", "microsoft", "mindtree", "morgan stanley",
        "mphasis", "myntra", "navi", "newgen", "nokia", "nutanix", "nvidia", "optum",
        "oracle", "ola", "oyo", "paypal", "paytm", "persistent", "philips", "phonepe",
        "publicis sapient", "pwc", "qualcomm", "quantiphi", "rakuten", "razorpay",
        "reliance", "salesforce", "samsung", "sap", "sap labs", "sapient", "servicenow",
        "shopify", "siemens", "sprinklr", "swiggy", "tally", "tata", "tata consultancy",
        "tcs", "tech mahindra", "texas instruments", "thales", "thoughtworks", "tiger analytics",
        "trilogy", "uber", "ust", "verizon", "visa", "vmware", "walmart", "wells fargo",
        "wipro", "wissen", "yardi", "zoho", "zomato", "zs", "zs associates", "zscaler",
        # Measured false positives from the first full run of this step: each
        # of these was masked because its first word is also a given name.
        "arthur andersen", "andersen", "ashok leyland", "leyland", "bharti",
        "carl zeiss", "zeiss", "coldwell banker", "mahindra", "morgan", "stanley",
        "tejas", "tejas networks",
    }
)

#: Technologies, languages, frameworks and tools. Many are single
#: capitalised words in running text, which is exactly the shape the NER
#: model reads as a surname.
_TECHNOLOGIES: Final[frozenset[str]] = frozenset(
    {
        "agile", "airflow", "ajax", "android", "angular", "ansible", "apache", "api",
        "aws", "azure", "babel", "bash", "bootstrap", "c", "c#", "c++", "cassandra",
        "celery", "chrome", "ci", "cd", "cloudformation", "cobol", "css", "dart",
        "django", "docker", "dom", "dotnet", "dynamodb", "eclipse", "elasticsearch",
        "electron", "excel", "express", "fastapi", "figma", "firebase", "flask",
        "flutter", "gcp", "git", "github", "gitlab", "golang", "go", "gradle", "grafana",
        "graphql", "groovy", "hadoop", "haskell", "hibernate", "hive", "html", "http",
        "https", "ios", "jakarta", "java", "javascript", "jdbc", "jenkins", "jest",
        "jira", "jquery", "json", "jsp", "jupyter", "jvm", "junit", "kafka", "keras",
        "kotlin", "kubernetes", "lambda", "laravel", "latex", "linux", "lucene",
        "macos", "matlab", "maven", "mongo", "mongodb", "mongoose", "mysql", "nestjs",
        "netty", "next js", "nextjs", "nginx", "nltk", "node", "node js", "nodejs",
        "numpy", "oauth", "opencv", "openstack", "pandas", "perl", "php", "pl sql",
        "plsql", "postgres", "postgresql", "postman", "powerbi", "power bi", "prisma",
        "prometheus", "pycharm", "pyspark", "python", "pytorch", "r", "rabbitmq",
        "react", "react js", "reactjs", "redis", "redux", "rest", "ruby", "rust",
        "scala", "scikit learn", "sklearn", "scrum", "seaborn", "selenium", "shell",
        "dev", "dsa", "software", "web", "web dev", "full stack", "fullstack",
        "snowflake", "soap", "solr", "spark", "spring", "spring boot", "spring mvc",
        "sql", "sqlite", "sqoop", "struts", "svelte", "swagger", "swift", "tableau",
        "tailwind", "tcp", "tensorflow", "terraform", "tomcat", "typescript", "ubuntu",
        "udp", "unix", "vue", "vue js", "vuejs", "webpack", "windows", "xml", "yaml",
        "zookeeper",
    }
)

#: Algorithms, data structures and theorems. Almost all are named after
#: their inventor, so the model is not even wrong to see a person - but
#: "Dijkstra" in these posts is the shortest-path algorithm, never a
#: candidate's classmate, and it is a topic the site needs to keep.
_ALGORITHMS: Final[frozenset[str]] = frozenset(
    {
        "aho corasick", "bellman ford", "bfs", "boyer moore", "dfs", "dijkstra",
        "dijkstra's", "dinic", "fenwick", "fermat", "floyd", "floyd warshall",
        "ford fulkerson", "gauss", "hamilton", "hamiltonian", "hoare", "huffman",
        "johnson", "kadane", "kadane's", "karger", "karatsuba", "kahn", "kmp",
        "knuth", "knuth morris pratt", "kosaraju", "kruskal", "kruskal's", "lamport",
        "levenshtein", "lru", "lfu", "manacher", "markov", "mo's", "moore", "morris",
        "newton", "paxos", "pratt", "prim", "prim's", "rabin", "rabin karp", "raft", "round robin", "robin",
        "sieve", "tarjan", "tarjan's", "trie", "warshall", "zobrist",
    }
)

#: Words that carry no identity of their own but sit inside mis-tagged spans
#: ("Kadane's Algorithm", "Amazon Interview"). They are listed so such a span
#: is kept whole: an entity is only kept when *every* word in it is known, so
#: these can never rescue a real name - "Rahul Sir" still has "rahul" in it.
_GENERIC: Final[frozenset[str]] = frozenset(
    {
        "algo", "algorithm", "algorithms", "approach", "aptitude", "assessment",
        "coding", "company", "conclusion", "discussion", "elimination",
        "experience", "format", "intro", "introduction", "interview",
        "interviewer", "method", "non", "note", "overview", "problem", "process",
        "developer", "engineer", "lead", "question", "questions", "result",
        "round", "rounds", "scheduling", "selection", "sharing", "sort",
        "sorting", "summary", "takeaway", "technique", "test", "the", "theorem",
        "tips", "variant", "verdict",
    }
)

#: Cities, states and countries named in these posts - the host centre, the
#: office location, a general-knowledge answer. The model files them as GPE
#: and they were masked whenever anything promoted that span.
_PLACES: Final[frozenset[str]] = frozenset(
    {
        "ahmedabad", "aligarh", "austin", "bangalore", "bengaluru", "berlin",
        "bhopal", "bhubaneswar", "chandigarh", "chennai", "china", "clara",
        "coimbatore", "delhi", "dublin", "enclave", "goa", "gurgaon", "gurugram",
        "guwahati", "hyderabad", "india", "indore", "jaipur", "jose", "kanpur",
        "kochi", "kolkata", "london", "lucknow", "madurai", "mountain view",
        "mumbai", "mysore", "nagpur", "nashik", "new delhi", "noida", "panchayati raj",
        "patna", "pune", "raipur", "ranchi", "san", "san francisco", "san jose",
        "santa", "santa clara", "saraswati pooja", "seattle", "singapore", "surat",
        "sydney", "taiwan", "tokyo", "toronto", "trivandrum", "uk", "usa",
        "vadodara", "varanasi", "visakhapatnam", "vizag",
    }
)

#: Everything never replaced with `[NAME]`, compared lowercased.
ALLOWLIST: Final[frozenset[str]] = (
    _COMPANIES | _TECHNOLOGIES | _ALGORITHMS | _GENERIC | _PLACES
)

#: Given names, the positive evidence that a span really is a person.
#:
#: This list exists because the PERSON model alone is unusable on this corpus.
#: Measured over all 4,839 posts, masking every non-allowlisted PERSON span hit
#: 3,482 posts and removed "String Builder", "Constructor Overloading",
#: "Greedy Algorithms", "JIT Compiler", "Core Java", "Bangalore" and
#: "GeeksforGeeks" among thousands of others: these posts are written in
#: Title Case headings and technical terms, which is exactly the shape the
#: model reads as a surname. That set is open-ended, so it cannot be excluded
#: by listing it; the set of *given names* can be listed, so the test is
#: inverted - a span is masked when something positively marks it as a person,
#: not whenever nothing marks it as a technology.
#:
#: Indian names dominate because the corpus is Indian campus hiring; common
#: Western names follow for international posts. A name that is also a
#: technology or an algorithm ("Ruby", "Prim", "Moore") is removed from this
#: set below, because keeping the corpus' vocabulary wins (issue #07).
_GIVEN_NAMES: Final[frozenset[str]] = frozenset(
    """
    aadhya aakash aarav aarti aashish aayush abhay abhijeet abhilash abhinav
    abhishek achal aditi aditya adnan afreen agam ajay ajit akanksha akash
    akhil akshay akshara alok aman amar amit amol amrita anand ananya anchal
    aniket anil anirudh anish anita anjali ankit ankita ankur anmol anshu
    anshul anubhav anuj anupam anurag anusha apurva archana arjun arnab arpit
    arun aryan asha ashish ashok ashwin asmita atul avinash ayush
    babita balaji basant bhanu bharat bharti bhavana bhavesh bhavya bhupendra
    bhuvan bipin brijesh
    chaitali chaitanya chandan chandni chetan chhavi chirag
    daksh damini darshan debasis deepa deepak deepika dev devanshu dhanush
    dharmendra dhiraj dhruv dinesh dipanshu divya divyansh
    ekta eshan
    falguni farhan fatima
    gagan ganesh garima gaurav gautam geeta girish gitanjali gopal govind
    gunjan gurpreet
    harish harsh harshad harshit harshita hemant himanshi himanshu hitesh
    indra ishaan ishika isha
    jagdish jahnavi jaideep jatin jay jaya jayesh jeevan jigar jitendra jyoti
    kabir kajal kalyan kamal kanika kapil karan karthik kartik kashish kaushal
    kavita kavya keshav khushi kiran kirti kishore komal krishna kriti kumar
    kunal kushagra
    lakshay lakshmi lalit lavanya leela lokesh
    madhav madhuri mahesh mamta manas manasi mandeep manish manisha manoj
    mansi mayank meenakshi megha mehak mihir milan mitali mohit mohan
    mrinal mukesh mukul muskan
    nachiket nagesh nakul namita namrata nandini naren naresh navdeep naveen
    navya neelam neeraj neha nidhi nikhil nikita nilesh nirmal nischay nisha
    nishant nitin nitish niyati
    om omkar
    pallavi pankaj paras parth parul payal pooja poonam prabhat prachi pradeep
    pragati prajwal pranav pranay prashant prateek pratik pratiksha praveen
    pravin preeti prerna prince priya priyanka pulkit punit purnima pushkar
    rachit radhika raghav rahul raj rajat rajesh rajiv rakesh rakshit ram
    raman ramesh rashmi ravi reena renu rhea richa riddhi rishabh rishi riya
    rohan rohit roshan ruchi rupali
    sachin sagar sahil sai saket saksham salman samarth sameer samiksha
    sandeep sandhya sanjay sanjeev sankalp sanskar santosh sanya sarthak
    satish satyam saumya saurabh savita sayan shalini shantanu sharad shashank
    shaurya shefali shikha shilpa shivam shivani shobhit shradha shreya
    shrey shriya shruti shubham shweta siddharth siddhi simran smita sneha
    sohail sonal sonali sonam sourav sparsh srijan srikanth srinivas subham
    subhash sudhir sudip sujay sukanya suman sumit sunil sunita supriya
    suraj suresh surbhi surya sushant sushma swapnil swarnima swati
    tanmay tanu tanushree tanvi tapan tarun tejas tushar twinkle
    udit ujjwal umang uma upasana urvashi utkarsh utsav uttam
    vaibhav vaishnavi vandana varsha varun vasudha vedant veer venkat
    venkatesh vibhav vidya vijay vikas vikram vinay vineet vinod vipul
    viraj virat vishal vishnu vivek vrinda
    yash yashwant yogesh yogita
    zoya
    aaron abigail adam adrian aidan alan albert alex alexander alice alicia
    alison allen amanda amber amy andrea andrew angela ann anna anne anthony
    antonio arthur ashley audrey barbara benjamin bernard beth betty bill
    bob bradley brandon brenda brian bruce bryan caleb cameron carl carlos
    carol caroline carolyn catherine charles charlotte cheryl chris christian
    christina christine christopher cindy claire clara colin connor craig
    crystal cynthia daniel danielle david dawn deborah debra dennis diana
    diane dominic donald donna dorothy douglas dylan edward elaine eleanor
    elena eli elizabeth ella ellen emily emma eric erica erin ethan eugene
    eva evan evelyn frances francis frank fred gabriel gail gary george
    gerald gloria grace graham greg gregory hannah harold harry heather
    helen henry holly howard hugh ian irene isaac isabella jack jackie
    jacob james jamie jane janet janice jason jasmine jean jeffrey jennifer
    jeremy jerry jesse jessica jill jim joan joanna joe john johnny jonathan
    jordan jose joseph joshua joyce juan judith judy julia julian julie
    justin karen kate katherine kathleen kathryn kathy katie keith kelly
    kenneth kevin kim kimberly kyle larry laura lauren lawrence lee leonard
    leslie linda lisa logan lois loretta lori louis lucas lucy luke lydia
    lynn madison marcus margaret maria marie marilyn mario mark marsha martha
    martin mary mason matthew maureen maurice megan melanie melissa michael
    michelle mike mildred molly monica nancy naomi natalie nathan neil
    nicholas nicole noah norma norman olivia oscar owen pamela patricia
    patrick paul paula pedro peggy penny peter philip phillip phoebe rachel
    ralph randy raymond rebecca regina rhonda richard rita robert roberta
    robin rodney roger ronald rosa rose roy russell ruth ryan sally samantha
    samuel sandra sara sarah scott sean sharon sheila shirley simon sophia
    stanley stephanie stephen steve steven stuart susan suzanne sylvia
    tammy tara teresa terry theodore theresa thomas tiffany timothy tina
    todd tom tony tracy travis trevor tyler valerie vanessa veronica victor
    victoria vincent virginia walter wanda warren wayne wendy wesley william
    willie yvonne zachary zoe
    """.split()
)

#: Given names that are also ordinary words, functions, employers or places
#: here, and so are never evidence on their own: "ans = max(ans, count)",
#: "Mark all the test cases", "What Will Be Its Impact", "GAIL Interview
#: Experience", "located in Anna Nagar". Treating them as weak evidence when
#: a sentence was already under way was tried and measured: it masked `max`
#: inside code blocks and "max sum" in problem statements, taking the corpus
#: from 391 to 705 replacements, most of them wrong. Someone actually called
#: Mark is still masked when a cue introduces them ("the interviewer was
#: Mark"); with no cue and no second name beside it, the word stays.
_AMBIGUOUS_NAMES: Final[frozenset[str]] = frozenset(
    {
        "anna", "art", "bill", "dawn", "faith", "frank", "gail", "grace", "holly",
        "hope", "jean", "joy", "mark", "max", "may", "penny", "rose", "sunny", "will",
        "major", "mercy", "noble", "pride", "prince", "sunday", "victor",
    }
)

#: A name that is also project vocabulary is dropped from the gazetteer, so
#: "Ruby", "Prim" or "Moore" can never be the evidence that masks a span.
GIVEN_NAMES: Final[frozenset[str]] = _GIVEN_NAMES - (
    _COMPANIES | _TECHNOLOGIES | _ALGORITHMS | _AMBIGUOUS_NAMES
)



#: Words that mark the thing being named as an organisation: an employer, a
#: school, a team, a channel. Checked on the span itself and on what follows
#: it, because the corpus is full of "<Name> Interview Experience" titles and
#: "<Name> Senior Secondary School" employers whose first word happens to be
#: a given name ("Amar Nath Vidya Ashram", "Gail").
_ORG_MARKERS: Final[frozenset[str]] = frozenset(
    {
        "academy", "ashram", "bank", "campus", "channel", "college", "company",
        "consultancy", "consulting", "corp", "corporation", "drive", "experience",
        "experiences", "foundation", "group", "hiring", "hospital", "inc",
        "banker", "capital", "career", "enterprises", "hall", "holdings",
        "industries", "international", "institute", "interview", "interviews",
        "labs", "laboratories", "limited", "motors", "networks", "portal",
        "ventures",
        "ltd", "placement", "playlist", "private", "pvt", "recruitment", "school",
        "mahavidyalaya", "nagar", "niketan", "polytechnic", "sansthan", "services",
        "society", "solutions", "systems", "team", "technologies", "trust",
        "university", "vidya", "vidyalaya", "vidyapeetham", "vishwa",
    }
)

#: Connectors that sit inside an organisation's name without breaking it
#: ("Indian Institute of Technology", "Ernst and Young").
_ORG_CONNECTORS: Final[frozenset[str]] = frozenset({"of", "and", "&", "for", "the"})

#: Phrases that introduce a person even when the name itself is unusual
#: ("the interviewer was Thamizharasi"). Matched against the text immediately
#: before a span, so the cue has to sit next to it, not merely in the post.
_NAME_CUE: Final[re.Pattern[str]] = re.compile(
    r"""(?:\b(?:
        my\s+name\s+is | name\s+is | name\s+was | i\s+am | i'm | this\s+is
      | interviewer\s+was | interviewer\s+named | person\s+named
      | panelist\s+was | panelist\s+\d\s+was
      | interviewed\s+by
      | my\s+friend | friend\s+named | thanks\s+to | regards
      | mr | mrs | ms | dr | prof | mentor | mentored\s+by
    )\b[\s,:.'"-]*)\Z""",
    re.VERBOSE | re.IGNORECASE,
)

#: The subset of cues that can promote an ORG or GPE span. "thanks to",
#: "i'm" and "this is" are left out: they are followed by an employer or a
#: heading at least as often as by a person.
_NAMING_CUE: Final[re.Pattern[str]] = re.compile(
    r"""(?:\b(?:
        my\s+name\s+is | name\s+is | name\s+was | interviewer\s+was
      | interviewer\s+named | person\s+named | friend\s+named | regards
      | mr | mrs | ms | dr | prof | panelist\s+was
    )\b[\s,:.'"-]*)\Z""",
    re.VERBOSE | re.IGNORECASE,
)

#: Entity labels that can become a `[NAME]`. The model routinely files a
#: plainly introduced person under ORG or GPE instead ("the interviewer was
#: Franks" -> ORG, "Thanks to Ananya Krishnan" -> GPE), and those are exactly
#: the posts where a name is being handed out. Those two labels are therefore
#: candidates *only* behind a cue, which has to sit immediately before the
#: span - so "the interviewer was from Amazon" is untouched, because "from"
#: stands between the cue and the company.
_CUE_ONLY_LABELS: Final[frozenset[str]] = frozenset({"ORG", "GPE"})

#: How far back the cue is looked for: long enough for "my name is ", short
#: enough that a cue in the previous sentence cannot reach the span.
_CUE_WINDOW: Final[int] = 24

#: Non-letters are folded out before an allowlist lookup so "Spring-Boot",
#: "Spring Boot" and "SpringBoot" all reach the same key as the stored one.
_NON_LETTER: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9+#]+")

#: A trailing possessive, dropped before folding. Without this, "Dijkstra's"
#: folds to "dijkstra s" and the stray "s" - which is not a technology - would
#: make the whole phrase look like it contains a name.
_POSSESSIVE: Final[re.Pattern[str]] = re.compile(r"['\u2019]s\b")

_nlp: Language | None = None


def _normalise(word: str) -> str:
    """Fold a word or phrase to its allowlist key: lowercase, single spaces."""
    return _NON_LETTER.sub(" ", _POSSESSIVE.sub("", word.lower())).strip()


def load_model() -> Language:
    """Return the cached spaCy pipeline, loading it on first use.

    Import and load are deferred to here so that importing `core.pii` stays
    cheap for callers that only want the regexes, and so the error message
    about a missing model appears when text is actually masked.
    """
    global _nlp
    if _nlp is None:
        import spacy  # imported lazily: see docstring

        try:
            _nlp = spacy.load(SPACY_MODEL, disable=list(_UNUSED_COMPONENTS))
        except OSError as error:  # model package not installed
            raise RuntimeError(
                f"spaCy model {SPACY_MODEL!r} is not installed. "
                "Install it with: python -m pip install -r backend/requirements.txt"
            ) from error
    return _nlp


def is_allowlisted(entity_text: str) -> bool:
    """True if `entity_text` names something that is not a person.

    Two checks, because the model's span rarely lines up with the allowlist
    entry: the whole phrase ("Spring Boot"), then every token on its own
    ("Dijkstra" inside "Dijkstra Algorithm"). A span is only kept when *all*
    of its words are known non-names, so "Rahul Spring" is still masked.
    """
    key = _normalise(entity_text)
    if not key:
        # Punctuation-only span: nothing to mask, and nothing to lose.
        return True
    if key in ALLOWLIST:
        return True
    words = key.split()
    return all(word in ALLOWLIST or word in _TAG_WORDS for word in words)


def _holds_given_name(entity_text: str) -> bool:
    """True if a known given name sits inside the span.

    Used to let an ORG or GPE span through ("Ananya Krishnan" is filed as GPE),
    without letting every employer through: the checks in `looks_like_person`
    still have to pass afterwards.
    """
    return any(
        len(word) >= 3 and word in GIVEN_NAMES
        for word in _normalise(entity_text).split()
    )


def organisation_follows(following_text: str) -> bool:
    """True if the text right after a span continues an organisation's name.

    An organisation is written as one unbroken run of capitalised words
    ("Amar Nath Vidya Ashram Senior Secondary School", "GAIL Interview
    Experience"), so the run is walked until the first lowercase word and
    checked for a marker. The word immediately after the span is checked
    whatever its case, because "the IBM team" and "the X team" are lowercase
    there. A real name is unaffected: in "Rahul Sharma from the Amazon team"
    the very next word is "from", which breaks the run at once.
    """
    words = following_text.split()
    if not words:
        return False
    first = _normalise(words[0])
    if first in _ORG_MARKERS:
        return True
    for word in words:
        if _normalise(word) in _ORG_CONNECTORS:
            continue
        # A lowercase word ends the organisation's name.
        if not word[:1].isupper():
            return False
        if _normalise(word) in _ORG_MARKERS:
            return True
    return False


def looks_like_person(
    entity_text: str, preceding_text: str = "", following_text: str = ""
) -> bool:
    """True if a PERSON span should be replaced with `[NAME]`.

    The model's label is treated as a candidate, not a verdict. A span is
    masked only on positive evidence that it names a human being - a known
    given name in it, or a cue phrase immediately before it - because on this
    corpus the label alone is wrong far more often than it is right (see
    `_GIVEN_NAMES`). The cost of that choice is a rare unusual name slipping
    through; the cost of the opposite choice was 3,482 posts with their
    technical vocabulary gutted.
    """
    has_cue = bool(_NAME_CUE.search(preceding_text[-_CUE_WINDOW:]))
    if is_allowlisted(entity_text):
        return False
    # Spans with digits are headings and problem names ("Round 2 Coding",
    # "nums1"), never a person as written.
    if any(character.isdigit() for character in entity_text):
        return False

    words = _normalise(entity_text).split()
    if not words:
        return False
    # An employer, school or team, whether the marker is inside the span or
    # carries on just after it.
    if any(word in _ORG_MARKERS for word in words):
        return False
    if organisation_follows(following_text):
        return False
    # A bare acronym ("SE", "JEE", "HR", "GFG") is a role, an exam or a site.
    if len(words) == 1 and entity_text.isupper():
        return False
    # Any technology, employer or algorithm word inside the span makes the
    # whole span a phrase about that thing ("Ruby on Rails", "Core Java"),
    # which outranks the chance that someone is called Ruby.
    if any(word in _COMPANIES or word in _TECHNOLOGIES or word in _ALGORITHMS for word in words):
        return False

    # An all-capitals token is read as an acronym unless a second word in the
    # span is also a given name ("AMAN KUMAR" is a sign-off; "GAIL" is a gas
    # company). `entity_text.split()` is used so case survives the folding.
    cased = entity_text.split()
    matches = [
        index
        for index, word in enumerate(words)
        if len(word) >= 3 and word in GIVEN_NAMES
    ]
    all_caps = {
        index for index, word in enumerate(cased) if word.isupper() and len(word) > 1
    }
    if matches and (len(matches) > 1 or not all_caps & set(matches)):
        return True

    return has_cue


def _person_spans(text: str) -> list[tuple[int, int]]:
    """Character ranges of PERSON mentions worth masking, latest first.

    Reverse order lets the caller splice replacements in without recomputing
    offsets after each one.
    """
    spans: list[tuple[int, int]] = []
    for entity in load_model()(text).ents:
        if entity.label_ != "PERSON" and entity.label_ not in _CUE_ONLY_LABELS:
            continue
        if entity.label_ in _CUE_ONLY_LABELS and not (
            _NAMING_CUE.search(text[: entity.start_char][-_CUE_WINDOW:])
            or _holds_given_name(text[entity.start_char : entity.end_char])
        ):
            continue
        # A span with no letters at all ("2", "- 3") is a model artefact.
        if not any(character.isalpha() for character in entity.text):
            continue
        # `@Override`, `@media`, `@Amazon`: the span is an identifier, and the
        # `@` sits either inside the span or immediately before it.
        if entity.text.startswith("@"):
            continue
        if entity.start_char > 0 and text[entity.start_char - 1] in _AT_PREFIXED:
            continue
        end = extend_over_surname(text, entity.end_char)
        if not looks_like_person(
            text[entity.start_char : end], text[: entity.start_char], text[end:][:60]
        ):
            continue
        spans.append((entity.start_char, end))
    # Overlaps are possible once spans grow, and the later span is the one
    # that was absorbed, so keep the first of any overlapping pair.
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            continue
        merged.append((start, end))
    return sorted(merged, reverse=True)


#: Words that end a name even though they are capitalised: a role or a place
#: written after it ("Regards, Sarah Kumar Senior Developer", "Ms. Priya HR").
_ROLE_WORDS: Final[frozenset[str]] = frozenset(
    {
        "analyst", "architect", "associate", "campus", "consultant", "developer",
        "director", "engineer", "fresher", "head", "hr", "intern", "junior", "lead",
        "manager", "mentor", "panelist", "president", "principal", "recruiter",
        "senior", "sir", "student", "trainee", "vp",
        # Sentence openers: capitalised, and never part of the name before them.
        "also", "and", "after", "but", "he", "hello", "hi", "it", "let", "me",
        "my", "now", "she", "so", "thanks", "the", "then", "they", "this", "we",
    }
)

#: A capitalised word that could continue a person's name: letters only, with
#: an optional initial's dot ("Roy T. Bennett").
_NAME_WORD: Final[re.Pattern[str]] = re.compile(r"[ \t]+([A-Z][A-Za-z]*\.?)")

#: How many words a masked span may absorb after it. Two covers a middle name
#: and a surname; more would start swallowing sentences.
_MAX_EXTRA_WORDS: Final[int] = 2


def extend_over_surname(text: str, end: int) -> int:
    """Return a new span end that includes a surname the model left out.

    The model often tags only the given name ("Thanks to **Ananya** Krishnan",
    "Regards, **AMAN** KUMAR") because it files these as GPE or ORG and gives
    up at the first token. Publishing the surname defeats the point of masking
    the given name, so capitalised words immediately after a masked span are
    absorbed - stopping at the first lowercase word, role word, employer,
    technology or organisation marker, which is where the name has ended.
    """
    for _ in range(_MAX_EXTRA_WORDS):
        match = _NAME_WORD.match(text, end)
        if not match:
            break
        raw = match.group(1)
        word = _normalise(raw)
        # "Thanks to GFG I had access": a lone capital is the pronoun, not a
        # surname. An initial is allowed, because it carries its dot ("Roy T.").
        if len(word) < 2 and not (raw.endswith(".") and len(word) == 1):
            break
        if not word or word in _ROLE_WORDS or word in _ORG_MARKERS or is_allowlisted(word):
            break
        end = match.end()
    return end


def _name_words(text: str, spans: list[tuple[int, int]]) -> set[str]:
    """Surface words from masked spans that are worth masking again.

    Only capitalised words that are not project vocabulary: the point is to
    carry a decision already made, not to widen it.
    """
    words: set[str] = set()
    for start, end in spans:
        for word in re.split(r"[^A-Za-z]+", text[start:end]):
            if len(word) >= 3 and word[:1].isupper() and not is_allowlisted(word):
                words.add(word)
    return words


def _repeat_spans(
    text: str, spans: list[tuple[int, int]], words: set[str]
) -> list[tuple[int, int]]:
    """Other occurrences of a name the model found only once.

    The model tags "Mark" in "I sat with Mark, a junior engineer" and misses
    it two sentences later; leaving the later ones would publish the name
    anyway, so a name identified anywhere in a text is masked throughout it.
    Scoped to this one string, so the function stays pure.
    """
    if not words:
        return []
    taken = [(start, end) for start, end in spans]
    extra: list[tuple[int, int]] = []
    pattern = re.compile(r"\b(?:%s)\b" % "|".join(sorted(map(re.escape, words))))
    for match in pattern.finditer(text):
        start, end = match.span()
        if any(start < span_end and span_start < end for span_start, span_end in taken):
            continue
        # The same word can head an organisation elsewhere in the post.
        if organisation_follows(text[end : end + 60]):
            continue
        extra.append((start, end))
        taken.append((start, end))
    return extra


def mask_names(text: str) -> str:
    """Replace PERSON mentions with `[NAME]`, keeping allowlisted spans."""
    spans = _person_spans(text)
    spans = sorted(spans + _repeat_spans(text, spans, _name_words(text, spans)), reverse=True)
    masked = text
    for start, end in spans:
        masked = f"{masked[:start]}{NAME_TAG}{masked[end:]}"
    return masked


def mask_contacts(text: str) -> str:
    """Replace emails, links and phone numbers with their tags (no model).

    Split out from `mask_text` so callers that must not load a model - and
    the tests - can exercise the exact half of the behaviour on its own.
    """
    masked = _EMAIL.sub(EMAIL_TAG, text)
    masked = _URL.sub(URL_TAG, masked)
    return _PHONE.sub(PHONE_TAG, masked)


def mask_text(text: str) -> str:
    """Return `text` with emails, links, phone numbers and names removed.

    Pure: same input, same output, no I/O on the text itself. Idempotent, so
    a pipeline step can be re-run over its own output - the tags it writes
    contain no address, digit or unknown name for a later pass to match.

    Empty or non-string-ish input is returned unchanged rather than raising:
    posts arrive from a scraper, and a missing field is normal.
    """
    if not text:
        return text
    return mask_names(mask_contacts(text))
