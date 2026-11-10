"""Five additional four-course GenAI package templates.

These are original outlines informed by the linked provider learning paths,
not copies of those programs or claims of measured popularity. Queries describe
section objectives; they are ready for the existing search_courses() function.
Difficulty and learning style are preferences to adapt to the learner, not hard
filters. Prerequisites describe assumed knowledge outside the four-course package.

No network access, model calls, catalog reads, or terminal input happen on import.
Run this module to print the definitions as JSON for terminal or web consumers.
"""

from dataclasses import asdict, dataclass
from typing import Literal

MIN_COURSES = 3
MAX_COURSES = 5


@dataclass(frozen=True)
class TemplateSection:
    section_id: str
    title: str
    objective: str
    retrieval_query: str
    preferred_difficulty: Literal['BEGINNER', 'INTERMEDIATE']
    learning_style: Literal['conceptual', 'hands_on', 'mixed']

    def __post_init__(self):
        for field in ('section_id', 'title', 'objective', 'retrieval_query'):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{field} must be a non-empty string.')
        if self.preferred_difficulty not in ('BEGINNER', 'INTERMEDIATE'):
            raise ValueError('Unsupported preferred difficulty.')
        if self.learning_style not in ('conceptual', 'hands_on', 'mixed'):
            raise ValueError('Unsupported learning style.')


@dataclass(frozen=True)
class PackageTemplate:
    template_id: str
    title: str
    goal: str
    goal_keywords: tuple[str, ...]
    prerequisites: tuple[str, ...]
    sections: tuple[TemplateSection, ...]
    source_urls: tuple[str, ...]

    def __post_init__(self):
        if not MIN_COURSES <= len(self.sections) <= MAX_COURSES:
            raise ValueError(f'A template must contain {MIN_COURSES} to {MAX_COURSES} sections, one course per section.')
        ids = [section.section_id.strip().casefold() for section in self.sections]
        titles = [section.title.strip().casefold() for section in self.sections]
        if len(set(ids)) != len(ids) or len(set(titles)) != len(titles):
            raise ValueError('Template sections must have distinct IDs and titles.')


# Additional to the previously proposed technical and conceptual templates.
ADDITIONAL_TEMPLATES = (
    PackageTemplate(
        template_id='genai_workplace_productivity',
        title='GenAI for Workplace Productivity',
        goal='Use AI assistants to improve everyday office tasks and workflows.',
        goal_keywords=('productivity', 'office', 'copilot', 'email', 'workflow'),
        prerequisites=('Basic familiarity with office documents and spreadsheets.',),
        sections=(
            TemplateSection(
                'workplace_foundations', 'AI Assistants at Work',
                'Understand workplace AI capabilities, limitations, and appropriate uses.',
                'Introduction to generative AI assistants ChatGPT Microsoft Copilot workplace productivity limitations',
                'BEGINNER', 'conceptual',
            ),
            TemplateSection(
                'workplace_prompting', 'Prompts for Everyday Tasks',
                'Write and refine prompts for summarizing, drafting, and planning.',
                'Practical prompt engineering for business writing emails summaries planning office tasks',
                'BEGINNER', 'hands_on',
            ),
            TemplateSection(
                'workplace_documents', 'Documents and Presentations',
                'Use an AI assistant to produce and revise office deliverables.',
                'Microsoft Copilot ChatGPT Word PowerPoint documents presentations office productivity exercises',
                'BEGINNER', 'hands_on',
            ),
            TemplateSection(
                'workplace_automation', 'Workflow Automation',
                'Automate a repeatable office workflow and review its output.',
                'Generative AI workflow automation practical email documents tasks human review',
                'INTERMEDIATE', 'hands_on',
            ),
        ),
        source_urls=(
            'https://learn.microsoft.com/en-us/training/paths/empower-workforce-copilot-use-cases/',
        ),
    ),
    PackageTemplate(
        template_id='genai_marketing_content',
        title='GenAI for Marketing and Content',
        goal='Plan, create, and review AI-assisted marketing content.',
        goal_keywords=('marketing', 'content', 'copywriting', 'brand', 'social media'),
        prerequisites=('Basic familiarity with a target audience and marketing goals.',),
        sections=(
            TemplateSection(
                'marketing_foundations', 'GenAI Marketing Foundations',
                'Identify appropriate marketing use cases and audience needs.',
                'Introduction to generative AI in marketing audience content strategy use cases',
                'BEGINNER', 'conceptual',
            ),
            TemplateSection(
                'marketing_copywriting', 'Prompting and Copywriting',
                'Create and revise written content for a consistent brand voice.',
                'ChatGPT prompt engineering marketing copywriting brand voice blog email content',
                'BEGINNER', 'hands_on',
            ),
            TemplateSection(
                'marketing_visuals', 'AI Visual Content',
                'Produce visual assets suitable for a marketing campaign.',
                'Generative AI image generation visual content marketing DALL-E Midjourney practical project',
                'BEGINNER', 'hands_on',
            ),
            TemplateSection(
                'marketing_responsibility', 'Ethical Marketing and Review',
                'Review AI marketing content for ethical risks and appropriate disclosure.',
                'Generative AI marketing ethics responsible content copyright disclosure bias review',
                'INTERMEDIATE', 'mixed',
            ),
        ),
        source_urls=(
            'https://www.coursera.org/specializations/generative-ai-in-marketing',
        ),
    ),
    PackageTemplate(
        template_id='genai_data_analytics',
        title='GenAI for Data Analytics',
        goal='Use AI to prepare data, analyze it, and communicate checked insights.',
        goal_keywords=('analytics', 'data analysis', 'excel', 'spreadsheet', 'visualization'),
        prerequisites=('Basic spreadsheet skills and introductory statistics.',),
        sections=(
            TemplateSection(
                'analytics_foundations', 'AI-Assisted Analysis Foundations',
                'Understand how generative AI supports the data-analysis workflow.',
                'Introduction to AI-powered data analysis ChatGPT generative AI analyst workflow limitations',
                'BEGINNER', 'conceptual',
            ),
            TemplateSection(
                'analytics_preparation', 'Data Preparation',
                'Use AI assistance to clean and transform data before analysis.',
                'Generative AI ChatGPT data cleaning preparation processing transformation quality practical',
                'BEGINNER', 'hands_on',
            ),
            TemplateSection(
                'analytics_exploration', 'Exploration and Analysis',
                'Investigate questions with AI-assisted spreadsheet or tabular analysis.',
                'ChatGPT generative AI Excel exploratory data analysis spreadsheets practical exercises',
                'INTERMEDIATE', 'hands_on',
            ),
            TemplateSection(
                'analytics_communication', 'Visualization and Communication',
                'Create visualizations and explain findings with appropriate checks.',
                'Generative AI data visualization communication insights charts data storytelling validation',
                'INTERMEDIATE', 'hands_on',
            ),
        ),
        source_urls=(
            'https://www.coursera.org/specializations/generative-ai-data-analyst',
        ),
    ),
    PackageTemplate(
        template_id='genai_rag_applications',
        title='Build RAG and Document-Q&A Applications',
        goal='Build and evaluate an LLM application grounded in retrieved documents.',
        goal_keywords=('rag', 'document', 'retrieval', 'chatbot', 'semantic search'),
        prerequisites=('Basic Python programming.', 'Basic familiarity with APIs and LLMs.'),
        sections=(
            TemplateSection(
                'rag_embeddings', 'Embeddings and Vector Search',
                'Understand embeddings, vector databases, and semantic retrieval.',
                'Embeddings vector databases semantic search foundations for retrieval augmented generation',
                'BEGINNER', 'conceptual',
            ),
            TemplateSection(
                'rag_pipeline', 'Document Retrieval Pipeline',
                'Build a document indexing and retrieval pipeline for RAG.',
                'Build retrieval augmented generation RAG document loading chunking indexing retrieval pipeline',
                'INTERMEDIATE', 'hands_on',
            ),
            TemplateSection(
                'rag_application', 'Document-Q&A Project',
                'Connect retrieval to an LLM in a working question-answering application.',
                'Project generative AI RAG LangChain document question answering application Python',
                'INTERMEDIATE', 'hands_on',
            ),
            TemplateSection(
                'rag_evaluation', 'Evaluate LLM Answers',
                'Evaluate generated answers and debug failures in an LLM application.',
                'Evaluating debugging large language model outputs generative AI answers quality hallucination',
                'INTERMEDIATE', 'mixed',
            ),
        ),
        source_urls=(
            'https://www.nvidia.com/en-us/learn/learning-path/generative-ai-llm/',
        ),
    ),
    PackageTemplate(
        template_id='genai_agents_automation',
        title='AI Agents and Workflow Automation',
        goal='Build tool-using AI agents and coordinate controlled workflows.',
        goal_keywords=('agent', 'agents', 'agentic', 'tools', 'multi-agent', 'automation'),
        prerequisites=('Basic Python programming.', 'Basic familiarity with LLM prompting and APIs.'),
        sections=(
            TemplateSection(
                'agents_foundations', 'Agent Foundations',
                'Understand agents, their components, and when to use them.',
                'Fundamentals building AI agents agentic AI reasoning planning tools memory',
                'BEGINNER', 'conceptual',
            ),
            TemplateSection(
                'agents_tools', 'Functions and Tools',
                'Give an agent access to functions and external tools.',
                'Functions tools agents LangChain LLM tool calling function calling practical',
                'INTERMEDIATE', 'hands_on',
            ),
            TemplateSection(
                'agents_coordination', 'Multi-Agent Workflow Project',
                'Coordinate agents with distinct roles in an applied workflow.',
                'Build multi-agent systems CrewAI agent workflow orchestration practical project',
                'INTERMEDIATE', 'hands_on',
            ),
            TemplateSection(
                'agents_governance', 'Agent Governance and Risk',
                'Assess agent risks and design oversight for automated actions.',
                'Agentic AI ethical governance risk human oversight agent guardrails responsible automation',
                'INTERMEDIATE', 'mixed',
            ),
        ),
        source_urls=(
            'https://www.deeplearning.ai/courses/multi-ai-agent-systems-with-crewai',
        ),
    ),
)


def get_additional_templates() -> list[dict]:
    """Return fresh, JSON-compatible definitions in learning order.

    These are section outlines, not selected course packages. Each section still
    needs catalog retrieval and package-level evaluation before recommendation.
    """
    import json

    return json.loads(json.dumps([asdict(template) for template in ADDITIONAL_TEMPLATES]))


if __name__ == '__main__':
    import json

    print(json.dumps(get_additional_templates(), indent=2))
