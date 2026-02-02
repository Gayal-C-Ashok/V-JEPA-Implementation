# Contributing to V-JEPA Implementation

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/yourusername/vjepa-implementation.git`
3. Create a new branch: `git checkout -b feature/your-feature-name`
4. Make your changes
5. Run tests: `pytest tests/`
6. Commit your changes: `git commit -m "Add some feature"`
7. Push to your fork: `git push origin feature/your-feature-name`
8. Create a Pull Request

## Development Setup

```bash
# Install in development mode with dev dependencies
pip install -e .[dev]

# Run tests
pytest tests/

# Format code
black vjepa/
isort vjepa/

# Type checking
mypy vjepa/

# Linting
flake8 vjepa/
```

## Code Style

- Follow PEP 8 guidelines
- Use Black for formatting (line length: 100)
- Use type hints where possible
- Write docstrings for all public functions and classes
- Keep functions focused and modular

## Testing

- Write unit tests for new features
- Ensure all tests pass before submitting PR
- Aim for >80% code coverage
- Test edge cases and error conditions

## Pull Request Process

1. Update README.md if adding new features
2. Add/update tests for your changes
3. Ensure all tests pass
4. Update documentation if needed
5. Reference any related issues in your PR description

## Reporting Bugs

Use GitHub Issues to report bugs. Include:
- Clear description of the bug
- Steps to reproduce
- Expected vs actual behavior
- Environment details (Python version, OS, etc.)
- Error messages or logs

## Feature Requests

We welcome feature requests! Please:
- Check if the feature has already been requested
- Clearly describe the feature and its benefits
- Provide examples or use cases

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on the code, not the person
- Help others learn and grow

## Questions?

Feel free to open a discussion on GitHub or reach out via email.

Thank you for contributing!
