"""
Curated sample documents, SEC Form 10-K filings, and Hugging Face benchmark rows
for BAIM 660 Text Summarization.
Includes business reports, corporate earnings calls, SEC 10-K filings (Items 1, 1A, 7),
and public Hugging Face benchmark datasets.
"""

# Interactive Demo presets (Business reports, earnings calls, financial news, SEC 10-K excerpts)
DEMO_PRESETS = {
    "SEC Form 10-K: NVIDIA Item 7 (MD&A - Data Center & AI)": {
        "category": "SEC Form 10-K",
        "title": "NVIDIA Corp - Form 10-K (Item 7: Management's Discussion and Analysis)",
        "text": """Management's Discussion and Analysis of Financial Condition and Results of Operations (Item 7):

Overview and Recent Developments:
NVIDIA pioneered accelerated computing to tackle challenges that ordinary computers cannot solve. Our Data Center segment revenue was $47.5 billion, up 217% from the prior fiscal year, driven by the compute platform transition to accelerated computing and generative artificial intelligence. Compute revenue increased significantly, driven primarily by our NVIDIA Hopper GPU architecture used for training and inferencing large language models, recommendation engines, and generative AI applications. Networking revenue also increased significantly, driven by the ramp of our Quantum-2 InfiniBand networking platform.

Customer Demand and Supply Dynamics:
Demand for our accelerated computing and AI platforms remains exceptionally broad-based across cloud service providers, GPU-specialized cloud providers, enterprise software companies, and consumer internet companies. While our supply of GPU architectures has increased substantially, demand continues to exceed supply across our next-generation Hopper and Blackwell architectures. Gross margin expanded by 1,580 basis points to 72.7%, reflecting favorable product mix toward high-margin Data Center compute architectures.

Research and Development Capital Allocation:
R&D expense increased 18% to $8.68 billion, primarily driven by investments in next-generation chip architectures, high-bandwidth memory (HBM3e) integration, and CUDA enterprise software libraries. We anticipate that capital spending across multi-node accelerated supercomputing systems will remain elevated as global data centers transition from general-purpose compute to accelerated computing."""
    },

    "SEC Form 10-K: Apple Item 1A (Risk Factors)": {
        "category": "SEC Form 10-K",
        "title": "Apple Inc. - Form 10-K (Item 1A: Risk Factors - Supply Chain & Regulatory)",
        "text": """Item 1A. Risk Factors:

Global Supply Chain Concentration and Geopolitical Risks:
The Company's business, results of operations, and financial condition depend significantly on the timely manufacture and distribution of its hardware products. A substantial majority of the Company's manufacturing partners and component suppliers are located in Greater China, India, and Southeast Asia. Political tensions, trade disputes, tariffs, public health crises, or regional conflicts affecting these regions could severely disrupt production yields and logistics schedules. Single-source component dependencies, including custom application processors fabricated by third-party foundries, present critical operational concentration risks that cannot be readily mitigated in the short term.

Regulatory Pressures on Digital App Store Ecosystems:
The Company faces increasingly stringent antitrust, competition, and privacy regulatory scrutiny globally, particularly under the European Union's Digital Markets Act (DMA) and ongoing Department of Justice investigations in the United States. Compliance requirements mandating third-party app sideloading, alternative payment processing rails, and interoperability mandates may adversely affect the Company's Services gross margins and dilute the integrated user security experience of iOS. Continued legislative initiatives targeting digital platform economics could force material modifications to our App Store commission models and service fee structures."""
    },

    "Tech Giant Q3 Earnings Call Excerpt": {
        "category": "Earnings Call",
        "title": "AlphaCorp Q3 Financial Results & AI Infrastructure Guidance",
        "text": """AlphaCorp reported strong third-quarter fiscal results today, with consolidated revenue reaching $84.2 billion, an increase of 14% year-over-year. Diluted earnings per share came in at $1.64, surpassing Wall Street consensus estimates of $1.52. Operating income expanded by 18% to $26.8 billion, driven primarily by stellar performance across enterprise cloud solutions and AI inference infrastructure. 

During the earnings conference call, Chief Executive Officer Sarah Jenkins emphasized the massive acceleration in customer adoption of generative AI workload platforms. 'Our Cloud Intelligence division grew 32% year-over-year, with over 65% of Fortune 500 companies now deploying our automated enterprise agents,' Jenkins stated. Chief Financial Officer David Chen outlined the company's capital allocation strategy, noting that capital expenditures for the upcoming fiscal year will increase to approximately $34 billion. This investment is directed toward next-generation high-density data centers, custom silicon accelerators, and multi-region low-latency fiber networks. 

On the operational side, hardware supply chain headwinds in Southeast Asia moderated significantly, improving gross margins by 120 basis points to 68.4%. Management provided fourth-quarter revenue guidance between $88.0 billion and $90.5 billion, representing 12% to 15% annual growth. While macroeconomic uncertainty remains a focal point for institutional investors, enterprise retention rates stood at 97.4%, illustrating robust pricing power and mission-critical software integration across global corporate clients."""
    },
    
    "Federal Reserve Economic & Monetary Policy Snippet": {
        "category": "Macroeconomic Policy",
        "title": "FOMC Statement on Inflation, Labor Markets, and Interest Rates",
        "text": """Recent economic indicators suggest that economic activity has continued to expand at a solid pace. Job gains have moderated compared to earlier in the year, and the unemployment rate has edged up slightly but remains low by historical standards. Inflation has eased substantially over the past year toward the Committee's 2 percent objective, though it remains somewhat elevated in core services and shelter components.

The Federal Open Market Committee seeks to achieve maximum employment and inflation at the rate of 2 percent over the longer run. In support of these goals, the Committee decided to reduce the target range for the federal funds rate by 25 basis points to 4.50 to 4.75 percent. In considering additional adjustments to the target range for the federal funds rate, the Committee will carefully assess incoming data, the evolving outlook, and the balance of risks.

The Committee will continue reducing its holdings of Treasury securities, agency debt, and agency mortgage-backed securities as described in its previously announced plans. The Committee is strongly committed to supporting maximum employment and returning inflation to its 2 percent objective. In assessing the appropriate stance of monetary policy, the Committee will monitor the implications of incoming information for the economic outlook, including readings on labor market conditions, inflation pressures, and financial and international developments."""
    },

    "Retail & Supply Chain Annual Strategy Report": {
        "category": "Business Strategy",
        "title": "Apex Logistics: Modernizing Omnichannel Supply Chains & ESG Goals",
        "text": """Apex Logistics Group published its comprehensive 2026 Strategic Outlook today, highlighting a fundamental pivot toward autonomous warehousing, automated demand forecasting, and sustainable fleet electrification. Over the past twelve months, the company experienced a 9% rise in gross shipment volume, processing over 420 million parcel units across North America and Western Europe.

However, escalating diesel fuel expenses and regional driver labor shortages created a 4.2% margin contraction during the first two quarters. In response, executive leadership approved a $450 million digital transformation initiative. This program incorporates computer-vision sorting hubs, automated guided vehicles (AGVs), and predictive inventory routing software. Early test facilities in Ohio and Germany demonstrated a 28% reduction in fulfillment cycle times and a 19% drop in unit sorting labor costs.

Furthermore, the board formally reaffirmed its commitment to Scope 1 and Scope 2 carbon neutrality by 2035. Apex committed to transitioning 40% of its last-mile delivery fleet to zero-emission battery electric vans by 2028, securing procurement agreements with two major commercial EV manufacturers. Management anticipates these efficiency measures will restore operating margins to 11.5% by fiscal year-end while providing a defensible moat against regional competitors."""
    }
}

# Hugging Face & Financial Benchmark Datasets
HF_BENCHMARK_DATASETS = {
    "sec_form_10k": {
        "name": "SEC Form 10-K Filings Benchmark (sec-api.io & EDGAR)",
        "hf_id": "sec-api.io/datasets/form-10k-content.json (EDGAR wnt)",
        "split": "Form 10-K Annual Filings (Item 1, 1A, 7)",
        "description": "Illustrative excerpts modeled on SEC Form 10-K annual reports covering Item 7 (MD&A), Item 1A (Risk Factors), and Item 1 (Business Operations) paired with executive reference summaries.",
        "samples": [
            {
                "id": "sec_10k_nvda_mda",
                "title": "NVIDIA Corporation - Form 10-K (Item 7: MD&A - Data Center Acceleration)",
                "article": """Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations:

Fiscal Year Performance and Market Transition:
Our Data Center revenue grew 217% to $47.5 billion, representing 78% of total consolidated revenue. This extraordinary acceleration reflects the structural platform shift from general-purpose computing based on central processing units to accelerated computing powered by our graphics processing units and CUDA software stack. Cloud service providers, sovereign national AI initiatives, and Fortune 500 enterprises contributed to historic order volumes for our HGX Hopper H100 and H200 server platforms.

Operating Margin Expansion and Cost Dynamics:
Consolidated GAAP gross margin rose to 72.7% compared to 56.9% in the prior fiscal year. The 1,580 basis point improvement was driven by high-value enterprise compute systems and favorable manufacturing economies of scale. Research and development investments increased by $1.35 billion to $8.68 billion as we accelerated tape-outs for the Blackwell B200 architecture and advanced liquid-cooled NVLink server racks.

Liquidity and Capital Structure:
Cash, cash equivalents, and marketable securities totaled $26.0 billion at year-end. Free cash flow surged to $27.0 billion, enabling the repurchase of $9.5 billion in common stock. We believe our liquidity reserves and operational cash flow will comfortably fund anticipated capital expenditure and semiconductor foundry prepayments over the next twelve months.""",
                "reference_summary": "NVIDIA's Data Center revenue surged 217% to $47.5 billion as enterprises shifted to accelerated computing and AI platforms. Gross margin expanded to 72.7%, while free cash flow reached $27.0 billion. Research spending grew to $8.68 billion to develop the next-generation Blackwell architecture, backed by $26.0 billion in liquidity."
            },
            {
                "id": "sec_10k_aapl_risks",
                "title": "Apple Inc. - Form 10-K (Item 1A: Risk Factors - Regulatory & Silicon Sourcing)",
                "article": """Item 1A. Risk Factors:

Risks Related to Third-Party Foundry Concentration and Geopolitical Volatility:
The Company contracts with a limited number of specialized manufacturing and wafer fabrication partners, primarily Taiwan Semiconductor Manufacturing Company (TSMC), to produce custom silicon chips used across iPhone, iPad, and Mac product families. Any physical disruption, natural disaster, geopolitical conflict, or trade restriction in Taiwan could curtail our ability to obtain vital microprocessors. Developing alternative foundry capacity requires billions of dollars and multiple calendar years; hence, supply disruptions cannot be quickly resolved and would substantially diminish product shipments and financial results.

Global Antitrust Scrutiny and Digital Market Regulations:
The Company's business model is subject to evolving regulations governing mobile application distribution platforms. Under the EU Digital Markets Act (DMA), the Company is designated as a gatekeeper, requiring structural changes that permit alternative app stores, web distribution, and external payment processing mechanisms within the European Economic Area. These changes could reduce App Store commission income, increase compliance expenses, and introduce new vector vulnerabilities to iOS user privacy and device security. Similar legislative scrutiny is underway across the United States, Japan, and South Korea.""",
                "reference_summary": "Apple's 10-K highlights critical dependency on single-source foundries like TSMC for custom processors, warning that geopolitical tensions could cause severe supply shortages. Additionally, regulatory enforcement under the EU Digital Markets Act and global antitrust probes threaten App Store commission revenue and user privacy frameworks."
            },
            {
                "id": "sec_10k_tsla_mda",
                "title": "Tesla, Inc. - Form 10-K (Item 7: MD&A - Automotive Margins & Energy Storage)",
                "article": """Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations:

Automotive Deliveries and Price Adjustments:
Total automotive revenues increased 15% to $82.4 billion, reflecting total vehicle deliveries of 1.81 million units across Model 3, Model Y, and initial Cybertruck shipments. However, industry-wide pricing adjustments and targeted promotional leasing incentives reduced automotive gross margins (excluding regulatory credits) from 26.2% to 18.2%. Reductions in raw material costs, particularly lithium carbonate and battery cell manufacturing efficiencies at Giga Texas and Giga Berlin, partially mitigated the impact of lower average vehicle selling prices.

Energy Storage Generation and Deployment:
Energy storage deployment reached a record 14.7 GWh, representing a 125% increase year-over-year. Energy generation and storage segment revenue expanded to $6.04 billion, with gross profits nearly quadrupling to $1.04 billion. The Lathrop Megapack Megafactory scaled production toward its 40 GWh annualized run rate, establishing energy infrastructure as the highest gross-margin growth vector within the corporation.

Capital Expenditures and Next-Generation Platform:
Capital expenditures were $8.90 billion, dedicated to tooling for the next-generation unboxed vehicle platform, Dojo AI supercomputing clusters, and full self-driving (FSD) training infrastructure. Operating cash flow remained robust at $13.26 billion, closing the year with $29.1 billion in unrestricted cash and marketable investments.""",
                "reference_summary": "Tesla delivered 1.81 million vehicles in the fiscal year generating $82.4 billion in automotive revenue, though price cuts reduced automotive gross margin to 18.2%. The energy storage business grew 125% to 14.7 GWh, while capital expenditures reached $8.90 billion to support next-gen manufacturing and AI computing infrastructure."
            },
            {
                "id": "sec_10k_msft_biz",
                "title": "Microsoft Corporation - Form 10-K (Item 1: Business Operations & Intelligent Cloud)",
                "article": """Item 1. Business:

Intelligent Cloud and Enterprise AI Integration:
Microsoft develops and supports software, services, devices, and solutions that empower digital transformation across the global economy. Our Intelligent Cloud segment encompasses public, private, and hybrid server products and cloud services, led by Azure. Through our strategic partnership with OpenAI and significant internal capital investments, Microsoft has infused generative AI capabilities across our entire product portfolio, including Microsoft 365 Copilot, GitHub Copilot, and Azure AI Services.

Segment Breakdown and Scaled Reach:
Our business is organized into three operating segments: Productivity and Business Processes (Office Commercial, LinkedIn, Dynamics 365), Intelligent Cloud (Azure, Windows Server, SQL Server), and More Personal Computing (Windows OEM, Surface devices, Xbox gaming). Azure revenue grew 29% in constant currency, supported by over 53,000 enterprise Azure AI customers. We operate over 300 data centers across more than 60 cloud regions globally.

Intellectual Property and Capital Intensity:
We protect our software and hardware through patents, trade secrets, and trademark protections. Sustaining leadership in cloud services and generative artificial intelligence requires sustained capital commitments in high-bandwidth network connectivity, custom accelerators (including Azure Maia and Cobalt processors), and renewable power generation agreements.""",
                "reference_summary": "Microsoft's Form 10-K details its cloud and enterprise AI strategy, centered on Azure and integrations like Microsoft 365 Copilot and GitHub Copilot. Azure grew 29% serving over 53,000 AI customers from over 300 data centers in more than 60 regions, supported by proprietary silicon and renewable infrastructure investments."
            }
        ]
    },

    "fns_annual_reports": {
        "name": "FNS Annual Report Summaries (UK company annual reports)",
        "hf_id": "ragha05/FNS_Summarization",
        "split": "test (259 rows)",
        "description": "UK company annual reports paired with gold summaries, from the Financial Narrative "
                       "Summarisation (FNS) task. The closest public match to 10-K summarization. Reports are "
                       "very long, so only the opening sections are summarized, and the gold summaries are "
                       "longer than ours, so expect lower ROUGE scores.",
        "text_field": "Annual Reports",
        "summary_field": "Gold Summaries",
        "target_words": 130,
        "samples": []   # no bundled rows: loaded live from Hugging Face
    },

    "cnn_dailymail": {
        "name": "CNN / DailyMail Benchmark (News & Corporate)",
        "hf_id": "cnn_dailymail",
        "split": "test (version 3.0.0)",
        "description": "Widely used text summarization benchmark featuring full-length articles paired with human-written multi-sentence highlights.",
        "samples": [
            {
                "id": "cnn_sample_01",
                "title": "Boeing Secures $4.8 Billion Commercial Airliner Deal at Aviation Expo",
                "article": """Boeing announced a significant commercial aviation agreement on Tuesday, securing orders for 35 of its 737 MAX 8 and MAX 9 aircraft from international carrier Nordic Skyway in a deal valued at approximately $4.8 billion at list prices. The agreement includes firm orders for 25 jets with options for 10 additional planes to be delivered between 2027 and 2030.

The deal marks a vital boost of confidence for the aerospace manufacturer as it seeks to stabilize production rates and restore supply chain predictability following recent quality control audits by federal regulators. Boeing Chief Executive Kelly Ortberg stated at the signing ceremony that Nordic Skyway's commitment reflects the operational efficiency and 14 percent lower fuel burn that the modernized fleet brings to European routes.

In addition to the aircraft purchase, Nordic Skyway signed a 10-year comprehensive maintenance and avionics analytics service contract with Boeing Global Services. Aviation analysts noted that while discounts are standard for major fleet renewals, the order provides Boeing with a solid backlog pipeline and signals renewed airline carrier demand for medium-haul narrowbody airliners.""",
                "reference_summary": "Boeing lands a $4.8 billion order from Nordic Skyway for up to 35 737 MAX jetliners. Deliveries will run from 2027 to 2030 and include a 10-year maintenance agreement. The deal provides a major confidence boost for the planemaker amid production stabilization efforts."
            },
            {
                "id": "cnn_sample_02",
                "title": "Global Semiconductor Alliance Announces $12 Billion R&D Foundry in Arizona",
                "article": """A consortium of leading microelectronics firms has formally finalized plans to construct a state-of-the-art $12 billion semiconductor research and packaging foundry in Chandler, Arizona. Backed by federal CHIPS Act subsidies and municipal tax incentives, the facility will specialize in advanced 2-nanometer wafer fabrication and 3D chiplet packaging architectures.

Construction is slated to begin early next quarter, with initial cleanroom operations targeted for the fourth quarter of 2027. Local economic development officials project the project will generate approximately 3,000 high-wage engineering and technical positions alongside an estimated 6,000 indirect regional construction jobs.

Industry stakeholders highlighted that consolidating advanced packaging capabilities inside the United States significantly reduces geopolitical vulnerabilities and ocean freight transit delays for automotive, aerospace, and high-performance computing manufacturers. The alliance also announced joint apprenticeship partnerships with Arizona State University and local community colleges to build a specialized workforce pipeline.""",
                "reference_summary": "A semiconductor consortium is investing $12 billion to build an advanced 2-nanometer chip and packaging foundry in Arizona. Supported by CHIPS Act incentives, the project will create 3,000 engineering jobs by 2027 and strengthen domestic supply chain resilience."
            }
        ]
    },
    
    "billsum": {
        "name": "BillSum Benchmark (Business & Legislative Summaries)",
        "hf_id": "billsum",
        "split": "test",
        "description": "Benchmark dataset consisting of US Congressional and state bills paired with official executive legislative summaries.",
        "samples": [
            {
                "id": "billsum_sample_01",
                "title": "Small Business Artificial Intelligence Integration and Security Act",
                "article": """An Act to direct the Administrator of the Small Business Administration to establish a grant and technical assistance program for small businesses adopting automated software and artificial intelligence cybersecurity solutions, and for other purposes.

Be it enacted by the Senate and House of Representatives of the United States of America in Congress assembled,

SECTION 1. SHORT TITLE.
This Act may be cited as the 'Small Business AI Integration and Security Act'.

SEC. 2. FINDINGS AND PURPOSE.
(a) Findings: Congress finds that emerging artificial intelligence tools provide significant productivity benefits to small commercial enterprises; however, small entities often lack the technical resources, capital, and cybersecurity defenses necessary to safely integrate these tools into existing operations.
(b) Purpose: The purpose of this Act is to establish a $250,000,000 competitive grant initiative to provide matching grants of up to $50,000 to eligible small businesses for purchasing licensed commercial AI software, hiring certified technology consultants, and completing NIST-compliant cybersecurity vulnerability audits.

SEC. 3. ADMINISTRATION AND OVERSIGHT.
The Administrator, in consultation with the Director of the National Institute of Standards and Technology (NIST), shall issue formal guidance within 180 days of enactment detailing application guidelines, non-discrimination requirements, and annual reporting criteria to ensure equitable distribution across rural and underserved enterprise zones.""",
                "reference_summary": "The Act establishes a $250 million competitive grant program administered by the SBA to help small businesses adopt artificial intelligence tools and improve cybersecurity. Eligible small businesses can receive matching grants up to $50,000 for software licensing, consulting, and NIST compliance audits."
            }
        ]
    }
}
