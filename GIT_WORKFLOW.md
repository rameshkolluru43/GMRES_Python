# Git Workflow Guidelines

## 🌿 Branch Strategy

We use a simplified Git Flow with the following branches:

- **`main`** - Production-ready code, always stable
- **`develop`** - Integration branch for features
- **`feature/*`** - Individual feature development
- **`hotfix/*`** - Critical bug fixes
- **`release/*`** - Release preparation

## 🔄 Workflow Process

### 1. Feature Development
```bash
# Start from develop
git checkout develop
git pull origin develop

# Create feature branch
git checkout -b feature/your-feature-name

# Work on your feature
git add .
git commit -m "feat: implement your feature"

# Push and create PR
git push origin feature/your-feature-name
```

### 2. Bug Fixes
```bash
# For hotfixes (urgent)
git checkout main
git checkout -b hotfix/critical-bug-fix

# For regular bugs
git checkout develop  
git checkout -b feature/fix-bug-description
```

### 3. Release Process
```bash
# Create release branch
git checkout develop
git checkout -b release/v1.1.0

# Final testing and version bumps
git commit -m "chore: bump version to 1.1.0"

# Merge to main and develop
git checkout main
git merge release/v1.1.0
git tag v1.1.0

git checkout develop
git merge release/v1.1.0
```

## 📋 Commit Guidelines

### Commit Message Format
```
type(scope): subject

body

footer
```

### Types
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation
- `style`: Formatting, missing semicolons, etc.
- `refactor`: Code change that neither fixes a bug nor adds a feature
- `test`: Adding missing tests
- `chore`: Maintain, dependencies, etc.
- `perf`: Performance improvements

### Examples
```bash
feat(cpp): add GPU acceleration support
fix(python): resolve memory leak in Chebyshev solver
docs(readme): update installation instructions for macOS
test(cpp): add comprehensive boundary condition tests
perf(solver): optimize matrix assembly by 40%
```

## 🔍 Code Review Process

### Before Submitting PR
- [ ] Code follows project style guidelines
- [ ] All tests pass (`./build.sh --test` for C++, `pytest` for Python)
- [ ] Documentation is updated
- [ ] Performance impact is considered
- [ ] No merge conflicts with target branch

### PR Requirements
- [ ] Clear title and description
- [ ] Link to related issues
- [ ] Screenshots/examples for UI changes
- [ ] Performance benchmarks for optimization PRs
- [ ] Breaking changes clearly documented

### Review Checklist
- [ ] Code correctness and logic
- [ ] Performance implications
- [ ] Security considerations
- [ ] Documentation completeness
- [ ] Test coverage
- [ ] Style compliance

## 🏷 Tagging Strategy

### Version Format
We use Semantic Versioning (SemVer): `MAJOR.MINOR.PATCH`

- **MAJOR**: Incompatible API changes
- **MINOR**: Backward-compatible functionality additions
- **PATCH**: Backward-compatible bug fixes

### Tag Examples
```bash
v1.0.0    # Initial release
v1.1.0    # New features added
v1.1.1    # Bug fixes
v2.0.0    # Breaking changes
```

### Release Tags
```bash
# Create annotated tag
git tag -a v1.0.0 -m "Release version 1.0.0"

# Push tags
git push origin --tags
```

## 🚀 Continuous Integration

### Automated Checks
- **Build Tests**: Both C++ and Python builds
- **Unit Tests**: Comprehensive test suites
- **Performance Tests**: Benchmark regression
- **Documentation**: Docs build successfully
- **Style Checks**: Code formatting compliance

### GitHub Actions (Future)
```yaml
# .github/workflows/ci.yml
name: CI
on: [push, pull_request]
jobs:
  cpp-build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Build C++
        run: cd cpp && ./build.sh --test
  
  python-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Test Python
        run: cd python && python -m pytest tests/
```

## 📦 Release Process

### Pre-release Checklist
- [ ] All tests passing
- [ ] Documentation updated
- [ ] Version numbers bumped
- [ ] CHANGELOG updated
- [ ] Performance benchmarks run
- [ ] Cross-platform testing completed

### Release Steps
1. **Create Release Branch**: `git checkout -b release/vX.Y.Z`
2. **Final Testing**: Run comprehensive test suite
3. **Version Bump**: Update version in all files
4. **Update Docs**: README, CHANGELOG, API docs
5. **Merge to Main**: `git checkout main && git merge release/vX.Y.Z`
6. **Tag Release**: `git tag -a vX.Y.Z -m "Release vX.Y.Z"`
7. **Merge to Develop**: Keep develop updated
8. **Push Everything**: `git push origin main develop --tags`

## 🔧 Local Development Setup

### Git Configuration
```bash
# Set up Git user (one time)
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"

# Useful aliases
git config --global alias.co checkout
git config --global alias.br branch
git config --global alias.ci commit
git config --global alias.st status
git config --global alias.lg "log --oneline --graph --decorate"
```

### Pre-commit Hooks (Recommended)
```bash
# Install pre-commit
pip install pre-commit

# Set up hooks (if .pre-commit-config.yaml exists)
pre-commit install
```

## 🎯 Best Practices

### Commit Practices
- **Small, Focused Commits**: One logical change per commit
- **Clear Messages**: Describe what and why, not how
- **Test Before Commit**: Ensure code works
- **Atomic Commits**: Each commit should be buildable

### Branch Practices
- **Short-lived Branches**: Merge features quickly
- **Descriptive Names**: `feature/add-gpu-support` not `feature/stuff`
- **Clean History**: Rebase if needed before merging
- **Delete Merged Branches**: Keep repository clean

### Collaboration Practices
- **Pull Before Push**: Stay updated with remote changes
- **Code Reviews**: All changes require review
- **Documentation**: Update docs with code changes
- **Communication**: Discuss large changes before implementation

This workflow ensures code quality, collaboration, and maintainable project history! 🚀