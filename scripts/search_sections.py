"""Retrieve courses and display a final package for an accepted learning outline."""

if __package__:
    from .adpy_genai_course_recommendation.retrieval_cli import main
else:
    from adpy_genai_course_recommendation.retrieval_cli import main


if __name__ == '__main__':
    main()
