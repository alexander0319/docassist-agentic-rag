# DocAssist — материалы проверки

Откройте report.md. Финальное решение — student_solution.py. Две конфигурации в configs/quality_final.json и configs/efficient_final.json. Файлы quality.json и efficient.json являются их побайтовыми копиями для совместимости. Базовый профиль — reference.json.

## Повтор
Загрузите DocAssist.ipynb в чистый Colab T4 и выполните все ячейки. Блокнот содержит корпус и исходники. Дождитесь DocAssist_results.zip. Новые CSV требуют отдельной оценки. Веса скачиваются из Hugging Face и не входят в комплект. Сводка основной серии — final.log. F и R содержат пары в разном порядке, Q — запуск на качество. Воспроизведение в другой среде может изменить время и ответы.

Из каталога распакованного архива доступны команды
- python check_contracts.py student_solution
- python review_results.py results/Q_quality_final
- python demo.py "three retrieval" "five retrieval"

Для повторения дополнительных опытов скопируйте проект без results в отдельную чистую директорию Linux с T4, установите зависимости requirements.txt поверх CUDA PyTorch и выполните python reproduce.py research. Не запускайте в папке исходных замеров. Скрипт временно переключает версии решения. В пилотах с разбиением и в AB/BA использовался pilot_solution.py, в pilot4 и pilot1 — comparison_solution.py, в первом student_smoke — early_solution.py. Остальные ранние проверки сохранены для истории. Хеши в каждой серии соответствуют коду на момент опыта. Ключи параметров исходной серии сохранены в manifest.json. Контроль обновлений — update_probe.json, update_probe_dense.json и update_probe_edit.json. Своя правка выполняется changes.py.

Разметка в quality_review.csv подготовлена с помощью Codex. Одинаковые ответы с тем же вопросом, корпусом, разбиением и набором цитат оценены одинаково. Ячейки с оценками относятся только к сохранённым результатам. Для проверки конкретного ответа откройте traces.jsonl и сопоставьте question_id и repetition с CSV. Информация об использовании ИИ приведена в отчёте.
