# Architecture Diagram

Cerebrus is a local-first host monitoring and multi-signal review application. A React dashboard calls a FastAPI service, which gathers host and submitted-content signals, combines them through a rule-based fusion layer, and stores incidents and reviewed events in SQLite.

## Application Architecture

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
```mermaid
flowchart TD
    subgraph Client["Client Layer"]
        Browser["Web browser"]
        Dashboard["React dashboard"]
    end
    subgraph Service["Application Layer"]
        API["FastAPI REST service"]
        OS["Host OS detector"]
        Network["Passive network detector"]
        Phishing["Phishing rules and URL model"]
        QR["QR image decoder"]
        Fusion["Rule based fusion"]
        Review["Review data workflow"]
    end
    subgraph Host["Local Host"]
        Sensors["psutil system and socket APIs"]
        OpenCV["OpenCV image decoding"]
    end
    subgraph Data["Local Data"]
        SQLite[("SQLite incidents and review events")]
        Models[("Joblib model artifacts")]
        Datasets[("CSV and JSONL training data")]
    end
    subgraph Offline["Offline Tools"]
        Training["Model training and evaluation scripts"]
    end
    subgraph External["External Service"]
        Fonts["Google Fonts CDN"]
    end

    Browser -->|"renders"| Dashboard
    Dashboard -->|"local JSON over HTTP"| API
    API -->|"host snapshot"| OS
    API -->|"socket metadata"| Network
    API -->|"message or URL"| Phishing
    API -->|"uploaded image"| QR
    OS -->|"system metrics"| Sensors
    Network -->|"connection table"| Sensors
    QR -->|"decode image"| OpenCV
    QR -->|"derived URL check"| Phishing
    OS -->|"host signal"| Fusion
    Network -->|"network signal"| Fusion
    Phishing -->|"content signal"| Fusion
    QR -->|"image signal"| Fusion
    API -->|"full scan"| Fusion
    Fusion -->|"fused verdicts"| API
    API -->|"incident and review operations"| SQLite
    Review -->|"review and label events"| SQLite
    Phishing -->|"loads URL classifier"| Models
    OS -->|"loads anomaly model"| Models
    Network -->|"loads anomaly model"| Models
    Datasets -->|"offline training inputs"| Training
    Training -.->|"writes trained artifacts"| Models
    Dashboard -->|"font requests"| Fonts
```

### Technology Stack Summary

| Layer | Technology | Version | Purpose |
|---|---|---:|---|
| Client | React, Vite, Lucide React | 19.3.0, 8.3.2, 0.468.0 | Dashboard, review workflow, and development server |
| API | Python, FastAPI, Uvicorn | 3.13.2, 0.142.2, 0.54.0 | Local REST API and request orchestration |
| Host collection | psutil | 7.2.2 | OS metrics, process information, and passive socket metadata |
| URL model | scikit-learn, joblib | 1.7.2, 1.6.0 | Calibrated character n-gram URL classifier and model loading |
| Telemetry models | scikit-learn, joblib | 1.7.2, 1.6.0 | Optional host and network Isolation Forest baselines |
| Image decoding | OpenCV headless | 5.0.0.93 | QR code decoding |
| Persistence | SQLite | Python standard library | Local incident and reviewed-event storage |

### Data Storage & External Services

SQLite stores incident records and reviewed training events in `backend/app/incidents.db` by default; `CEREBRUS_DB` can override the path. Raw reviewed payloads are subject to the store's retention policy. Runtime models are loaded from local Joblib artifacts; CSV and JSONL files are used by offline training and evaluation tools. No cloud database, message broker, or external threat-intelligence API is used. The dashboard requests Google Fonts from its CDN.

### Key Architectural Decisions

- Detection modules emit `ModuleSignal` records; the fusion layer combines them, and the API controls incident persistence.
- The network sensor reads passive socket metadata only; it does not capture packet payloads. The current image path decodes QR codes and has no trained general image classifier.
- The live fusion path is rule-based. Offline demonstration training artifacts are separate from live scan decisions.

## Component Relationships

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
```mermaid
flowchart LR
    subgraph cPresentation["Presentation"]
        cDashboard["React dashboard"]
        cReviewPage["Review page"]
    end
    subgraph cApplication["API and Detection"]
        cFastAPI["FastAPI routes"]
        cScan["Scan orchestration"]
        cOS["OS monitor"]
        cNetwork["Network sensor"]
        cPhishing["Phishing analyzer"]
        cQR["QR scanner"]
        cFusion["Fusion engine"]
        cReview["Review workflow"]
    end
    subgraph cPersistence["Persistence and Artifacts"]
        cStore["SQLite store"]
        cDatabase[("Incidents and review events")]
        cModels[("Local model artifacts")]
        cTrainingData[("Training datasets")]
    end
    subgraph cInfrastructure["Host and Offline Tools"]
        cPsutil["psutil collectors"]
        cOpenCV["OpenCV decoder"]
        cTraining["Offline training tools"]
    end

    cDashboard -->|"REST requests"| cFastAPI
    cReviewPage -->|"review and labeling requests"| cFastAPI
    cFastAPI -->|"runs full scan"| cScan
    cFastAPI -->|"captures, labels, and exports"| cReview
    cScan -->|"collects host signals"| cOS
    cScan -->|"collects socket signals"| cNetwork
    cScan -->|"analyzes submitted content"| cPhishing
    cScan -->|"analyzes uploaded images"| cQR
    cOS -->|"collects metrics and listeners"| cPsutil
    cNetwork -->|"collects connections"| cPsutil
    cQR -->|"decodes QR payloads"| cOpenCV
    cQR -->|"scores derived URLs"| cPhishing
    cScan -->|"combines signals"| cFusion
    cFusion -->|"returns verdicts"| cFastAPI
    cFastAPI -->|"persists incidents"| cStore
    cReview -->|"stores labels and examples"| cStore
    cStore -->|"reads and writes"| cDatabase
    cPhishing -->|"loads URL classifier"| cModels
    cOS -->|"loads OS baseline"| cModels
    cNetwork -->|"loads network baseline"| cModels
    cTrainingData -->|"provides offline inputs"| cTraining
    cTraining -.->|"writes model artifacts"| cModels
```

### Component Inventory

| Component | Layer | Type | Responsibility |
|---|---|---|---|
| React dashboard | Presentation | Web application | Displays host state, detection results, incidents, and evaluation |
| Review page | Presentation | React component | Lists reviewable events and submits reviewer labels |
| FastAPI routes | API | REST entry point | Serves telemetry, detection, incident, and review endpoints |
| Scan orchestration | API | Request workflow | Collects applicable signals, groups subjects, and invokes fusion |
| OS monitor | Detection | Host sensor | Evaluates resource, process, and listener observations |
| Network sensor | Detection | Passive sensor | Evaluates established and listening socket metadata |
| Phishing analyzer | Detection | Rules and ML module | Applies message and URL rules plus the trained URL classifier |
| QR scanner | Detection | Image module | Decodes QR payloads and forwards embedded URLs for phishing checks |
| Fusion engine | Detection | Rules engine | Combines module signals into subject-level verdicts |
| Review workflow | API | Data workflow | Captures examples, applies labels, and exports eligible reviewed data |
| SQLite store | Persistence | Data access module | Stores incidents and review events and enforces raw-payload retention |
| Local model artifacts | Persistence | Filesystem artifacts | Supplies the URL classifier and optional telemetry anomaly models |
| Offline training tools | Offline processing | Training scripts | Trains or evaluates models from local datasets and telemetry |
| psutil collectors | Infrastructure | Host integration | Reads local system and socket data |
| OpenCV decoder | Infrastructure | Image library | Decodes QR payloads from submitted images |
