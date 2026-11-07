# Методы оценки и минимизации кредитных рисков на основе непрерывной оптимизации

Научная обзорно-методическая статья по кредитному скорингу в формате сборника НИТУ «МИСИС».

## Структура

- `article.tex` — статья: введение, анализ работ, постановка задачи, описание методов, литература.
- `misisarticle.cls` — LaTeX-класс по мотивам открытого шаблона [sadekovlar/misis-article-latex](https://github.com/sadekovlar/misis-article-latex), лицензия LPPL 1.3c.
- `.github/workflows/build.yml` — сборка PDF в GitHub Actions.

## Сборка

Нужен XeLaTeX с пакетами `polyglossia`, `fontspec`, `titlesec`, `latexmk`.

```bash
xelatex -interaction=nonstopmode -halt-on-error article.tex
xelatex -interaction=nonstopmode -halt-on-error article.tex
```

После `push` в ветку `main` перейти в **Actions → Build article PDF → последний запуск → Artifacts → credit-risk-article-pdf**.

## Перед сдачей

1. Используйте **Fork** исходного [шаблона статьи](https://github.com/sadekovlar/misis-article-latex) через GitHub.
2. Перенесите `article.tex`, `misisarticle.cls`, `.github/workflows/build.yml`, `README.md` из этого архива в форк (при желании сохраните *исходный* `misisarticle.cls` из форка: он совместим по используемым командам).
3. Проверьте ФИО/почту, согласуйте классификационные коды (в статье оставлены пустыми).
4. Убедитесь, что Actions успешно завершился и доступен PDF.
5. Отправьте ссылку на созданный форк преподавателю.

В статье не заявлены собственные результаты экспериментов. Обзор подготовлен на основе предоставленных материалов НИР и литературных источников.
