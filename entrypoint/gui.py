import sys
from copy import deepcopy
from pathlib import Path

# Direct execution must prefer this checkout over another installed beamSP.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from config import settings as cfg
from core import reporting
from core.data.loader import load_dataset_bundle
from core.data.schema import Dataset
from core.evaluation.runner import run
from core.evaluation.tuning import TuningCancelled, tune_method
from core.formula.power_law import PowerLawForm
from core.labels import GROUP_LABELS, GROUP_ORDER, method_label, target_label
from core.models.bioinspired.formula_search import FormulaSearchModel
from core.models.bioinspired.optimizers import OPTIMIZERS
from core.models.registry import available_models, model_class
from entrypoint.dataset_panel import DatasetPanel
from entrypoint.method_parameters import MethodParameters

BIO_METHOD_NAMES = {f"bio_{opt}" for opt in OPTIMIZERS}

HELP_HTML = """
<h3>Как пользоваться</h3>
<ol>
<li><b>Датасет и разметка</b> — в левой вкладке загрузите CSV/XLSX с заголовками, выберите Feature/Target/Group,
задайте единицы и шум. Без Group отметьте Profile key. Выберите сохранённую
разметку из списка или загрузите JSON из другой папки. «Сохранить разметку как…»
сохраняет отдельный файл с вашим названием.</li>
<li><b>Обучение</b> — во второй левой вкладке выберите цели, методы и параметры синтеза.
Кнопки запуска и экспорта доступны под обеими вкладками.</li>
<li><b>Целевая величина</b> — выберите одну или несколько целей из текущей схемы.
Для старого файла доступны СП 63.13330 и руководство 1978 г.</li>
<li><b>Методы</b> — можно выбрать несколько сразу, просто кликая по нужным
строкам (клик в любом месте строки ставит или снимает галочку — Ctrl/Shift
не нужны), тогда в результатах они будут показаны рядом для сравнения.
Список сгруппирован по типу метода, группы сворачиваются кликом по
заголовку.</li>
<li><b>Фиксация показателей степени</b> — появляется, если среди выбранных
методов есть биоинспирированные (генетический алгоритм / дифференциальная
эволюция / рой частиц / CMA-ES). Задайте нужные значения (например
H = s = R = 1, E = 0), затем отметьте галочкой «+ фикс.» те методы, для
которых хотите дополнительно прогнать зафиксированную версию — обычная
(свободная) версия остаётся в прогоне, обе строки можно сравнить в
результатах.</li>
<li><b>Параметры методов</b> — раскройте раздел, выберите метод и измените настройки.
Размеры слоёв задаются через запятую, Seed общий для запуска. Сброс восстанавливает
настройки выбранного метода; значения сохраняются в пределах сеанса.</li>
<li><b>Степенная модель CMA-ES</b> — начальный шаг σ₀ можно задать вручную или
оставить 0 для автоматического значения. Нормализация приводит координаты поиска
к диапазону [0, 1], в котором автоматический шаг равен 0,25. Двусторонние границы
действуют всегда. Отдельная галочка включает штраф за выход за границы.</li>
<li><b>Синтез образцов</b> — добавляет к исходным строкам искусственные
образцы с небольшим случайным разбросом входов (Q<sub>дв</sub> при этом не
пересчитывается) для устойчивости моделей, чувствительных к размеру выборки.
Можно отключить или изменить число образцов на профиль.</li>
<li><b>Запустить</b> — прогон по схеме Leave-One-Group-Out (обучение на остальных
профилях, проверка на отложенном). Результат: таблица «метод × метрики»,
графики предсказание/RMSE и разбивка по профилям, а для методов, выводящих
явную формулу — отдельная вкладка «Формулы».</li>
<li><b>Экспорт…</b> — становится активной после первого прогона.
Перед экспортом выберите «Сохранить всё» или «Сохранить только Excel»,
затем папку для сохранения. Полный экспорт включает Excel с исходными данными и предсказаниями LOGO,
сведения о данных в JSON, CSV с таблицей
метрик и PNG с графиками по каждой посчитанной целевой величине, а если
среди методов были формульные — ещё и PNG со списком формул.</li>
</ol>
<h3>Роли колонок</h3>
<p>Роль определяет, как программа использует колонку датасета:</p>
<ul>
<li><b>Feature — входной признак.</b> Величина, по которой модель предсказывает
результат: например, высота H, толщина s или модуль упругости E.
Входами модели становятся только включённые через Use признаки.</li>
<li><b>Target — предсказываемая величина.</b> Известные экспериментальные значения,
по которым модель обучается и проверяется, например Q. Можно назначить несколько
Target, затем выбрать нужные во вкладке «Обучение». Target нельзя одновременно
передавать на вход модели или использовать как Profile key.</li>
<li><b>Group — идентификатор группы.</b> Например, profile_id: одинаковые значения
объединяют строки одного профиля. При проверке LOGO программа по очереди оставляет
целую группу для проверки и обучается на остальных. Выберите одну включённую
колонку Group; для проверки нужны минимум две группы. Group не становится
входным признаком.</li>
<li><b>Metadata — справочная информация.</b> Например, шифр образца, дата или
комментарий. Колонка сохраняется в данных, но сама по себе не участвует
в обучении и не является целью.</li>
<li><b>Ignore — не использовать.</b> Для лишних, устаревших или пока не назначенных
колонок. Данные не удаляются, и роль можно изменить позже. Как и Metadata,
такая колонка сама по себе не подаётся модели.</li>
</ul>
<h3>Параметры таблицы разметки</h3>
<table border="1" cellspacing="0" cellpadding="6" width="100%">
<tr><th>Параметр</th><th>Что означает</th></tr>
<tr><td><b>Column</b></td><td>Исходное название колонки в CSV/XLSX.
По нему сопоставляются данные и сохранённая разметка. В таблице название
не редактируется.</td></tr>
<tr><td><b>Role</b></td><td>Назначение колонки: Feature, Target, Group,
Metadata или Ignore. Описание ролей приведено выше.</td></tr>
<tr><td><b>Use</b></td><td>Включает колонку в назначенной роли.
Снятая галочка исключает Feature из входов, Target из целей, Group из явной
группировки. Галочка у Metadata или Ignore не превращает их в признаки.
Настройка Profile key действует отдельно от Use.</td></tr>
<tr><td><b>Unit</b></td><td>Единица измерения, например мм, МПа или кН.
Это подпись: программа не пересчитывает значения при смене единицы.
Если данные в метрах, ввод «мм» не умножит их на 1000.</td></tr>
<tr><td><b>Noise ±</b></td><td>Абсолютная амплитуда случайного шума
для синтетических копий строки. Например, при значении 0.3 к признаку
добавляется случайное число от −0.3 до +0.3 в его единицах, а не процентах.
Работает при включённом синтезе только для числовых Feature типа numeric.
«Нет» или 0 оставляет значение без изменений. Для Target, Group, Metadata
и бинарных признаков шум не задавайте.</td></tr>
<tr><td><b>Type</b></td><td><b>numeric</b> — числовая величина;
<b>binary</b> — двоичный признак, например is_steel со значениями 0 и 1;
<b>categorical</b> — категория или строка, подходящая для Group или справочных
колонок. Для Feature и Target требуется numeric или binary с числовыми данными.
Выбор типа не кодирует произвольный текст в числа. Для распознанного материала
создаётся is_steel: сталь → 1, композит → 0.</td></tr>
<tr><td><b>Formula</b></td><td>Разрешает включать Feature в степенные модели:
биоинспирированные методы bio_*, Log-Linear LS и Log-Linear LS + TRF.
Если галочка снята, эти методы пропускают признак, а обычные модели продолжают
его использовать при включённом Use. Для включённых в степенную модель
признаков и целей нужны положительные значения.</td></tr>
<tr><td><b>Profile key</b></td><td>Определяет группы по сочетанию значений
отмеченных колонок, если нет включённой Group. Например, одинаковые H и s
могут обозначать один профиль. Можно отметить несколько колонок, в том числе
Metadata или Ignore; Target выбирать нельзя. Явная Group имеет приоритет.
Эта галочка сама по себе не добавляет колонку во входы модели.</td></tr>
<tr><td><b>Monotonic</b></td><td>Ожидаемое направление влияния Feature
для модели PINN: <b>↑</b> — при росте признака результат должен не уменьшаться;
<b>↓</b> — должен не увеличиваться; <b>нет</b> — направление не задано.
PINN штрафует нарушение этого условия при обучении; это мягкое ограничение,
а не строгая гарантия. На остальные методы параметр не влияет.</td></tr>
</table>
<p><b>Пример:</b> H и s — Feature, Q — Target, profile_id — Group,
комментарий — Metadata, ненужная старая колонка — Ignore. Если profile_id нет,
отметьте Profile key у колонок, которые действительно определяют один профиль.</p>
<h3>Физические ограничения PINN</h3>
<p>При обучении PINN добавляет к ошибке прогноза штраф за отрицательный
Q<sub>дв</sub> и нарушение направлений <b>Monotonic</b>. Чтобы штрафовать
рост прогноза при увеличении a/h<sub>0</sub> при прочих равных, выберите
<b>↓</b> в строке <code>a_h0</code> и нажмите <b>«Применить роли»</b>.
Сила обоих штрафов задаётся весом физического штрафа в параметрах PINN.</p>
<p>Скрытые слои используют гладкую активацию <b>Tanh</b>, выходной слой
линейный. <b>ReLU</b> выделяет нарушения при расчёте штрафов.</p>
<h3>Дополнительные настройки готового JSON</h3>
<p>В загруженной разметке могут храниться настройки, для которых нет отдельного
поля в таблице. Они сохраняются при редактировании ролей:</p>
<ul>
<li><b>minimum / maximum</b> — допустимые нижняя и верхняя границы значений
включённого Feature или Target. Выход за границы вызывает ошибку проверки;
значения автоматически не обрезаются.</li>
<li><b>positive_only</b> — требует строго положительных значений включённого
Feature или Target; ноль не допускается.</li>
<li><b>display_name</b> — подпись признака в настройках фиксации степеней.
Исходное имя колонки остаётся прежним.</li>
<li><b>target_key</b> — ключ цели, например SP63 для колонки Qдв_СП63.
Ключи включённых целей должны быть уникальными.</li>
<li><b>derived_from</b> — имя исходной колонки для вычисленного признака,
например колонки материала для is_steel. Программа проверяет, чтобы такой
признак не раскрывал модели значения Target или Group.</li>
</ul>
<p>После изменений нажмите <b>«Применить роли»</b> для проверки данных.
Чтобы сохранить вариант, задайте <b>название разметки</b> и нажмите
<b>«Сохранить разметку как…»</b>. Высоту таблицы можно изменить перетаскиванием
горизонтальной ручки под ней; двойной щелчок возвращает автоматическую высоту.</p>
<h3>Метрики</h3>
<ul>
<li><b>Qexp/Qpred_mean</b> — среднее отношение «эксперимент / предсказание»
по всем образцам (в идеале ≈ 1); систематическое завышение или занижение
метода сразу видно по отклонению от 1.</li>
<li><b>CV</b> — коэффициент вариации этого отношения (разброс/среднее):
насколько стабильно метод предсказывает от образца к образцу.</li>
<li><b>within15</b> — доля образцов (%), где отношение Qэксп/Qпред попало
в коридор ±15% от идеального.</li>
<li><b>MAPE</b> — средняя абсолютная процентная ошибка относительно
Qэксп.</li>
<li><b>MAE</b> — средняя абсолютная ошибка в кН.</li>
<li><b>MedianAE</b> — медианная абсолютная ошибка в кН (устойчивее к
выбросам, чем MAE).</li>
<li><b>RMSE</b> — среднеквадратичная ошибка в кН; таблица методов
отсортирована по этому столбцу.</li>
<li><b>RMSE_worst</b> — RMSE на самом сложном из отложенных профилей
(худший случай схемы Leave-One-Group-Out).</li>
<li><b>MaxError</b> — наибольшая абсолютная ошибка среди всех образцов, кН.</li>
<li><b>pct_negative</b> — доля предсказаний (%), ушедших в отрицательные
значения — физически невозможный результат, признак поломки метода на
конкретных данных.</li>
<li><b>pct_conservative</b> — доля предсказаний (%), не превышающих
экспериментальное значение (Qпред ≤ Qэксп) — то есть «в запас», а не
в опасную сторону завышения несущей способности.</li>
<li><b>R2</b> — коэффициент детерминации на проверке LOGO (по отложенным
профилям).</li>
<li><b>R2_train</b> — тот же R2, но посчитанный на данных, на которых
финальная модель обучалась (вся выборка) — показывает, насколько хорошо
метод в принципе способен описать данные.</li>
<li><b>overfit</b> = R2_train − R2(LOGO) — насколько модель переобучилась:
большая разница означает, что метод хорошо запоминает исходные профили,
но плохо обобщается на новый.</li>
</ul>
"""


def _fixed_bio_class(opt_name, fixed_exponents):
    optimizer = OPTIMIZERS[opt_name]

    class _FixedPowerLaw(FormulaSearchModel):
        name = f"bio_{opt_name}_fixed"

        def __init__(self, seed=cfg.SEED):
            super().__init__(optimizer, form=PowerLawForm(fixed_exponents=fixed_exponents), seed=seed)

    return _FixedPowerLaw


class CollapsibleSection(QWidget):

    def __init__(self, title, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._title = title
        self._summary = ""

        self._toggle = QPushButton()
        self._toggle.setCheckable(True)
        self._toggle.setFlat(True)
        self._toggle.setStyleSheet("QPushButton { text-align: left; padding: 6px 2px; font-weight: 600; }")
        outer.addWidget(self._toggle)

        self._body = QWidget()
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(4, 2, 4, 8)
        self._body.setVisible(False)
        outer.addWidget(self._body)

        self._toggle.toggled.connect(self._body.setVisible)
        self._toggle.toggled.connect(lambda _checked: self._refresh_text())
        self._refresh_text()

    def _refresh_text(self):
        arrow = "▾" if self._toggle.isChecked() else "▸"
        suffix = f"   [{self._summary}]" if self._summary else ""
        self._toggle.setText(f"{arrow}  {self._title}{suffix}")

    def set_summary(self, text):
        self._summary = text
        self._refresh_text()

    def set_open(self, is_open):
        self._toggle.setChecked(is_open)

    def layout_body(self):
        return self._body_layout


class RunWorker(QThread):
    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, model_names, targets, synth_cfg, dataset, factories=None, parameters=None, seed=cfg.SEED, fixed=None):
        super().__init__()
        self._model_names = model_names
        self._targets = targets
        self._synth_cfg = synth_cfg
        self._dataset = dataset
        self._factories = factories
        self._parameters = deepcopy(parameters)
        self._seed = seed
        self._fixed = deepcopy(fixed)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            result = run(
                model_names=self._model_names, dataset=self._dataset,
                targets=self._targets, model_factories=self._factories,
                synth_cfg=self._synth_cfg, seed=self._seed,
                model_parameters=self._parameters, fixed_exponents=self._fixed,
                cancel=lambda: self._cancelled,
                progress=lambda d, t, label: self.progress.emit(d, t, label),
            )
            self.finished_ok.emit(result)
        except Exception as exc:  # noqa: BLE001 - report worker failures to the GUI
            self.failed.emit(str(exc))


class TuneWorker(QThread):
    progress = pyqtSignal(int, int, str, float)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, method, targets, ranges, dataset, synth_cfg, seed, limit, fixed=None):
        super().__init__(); self.method = method; self.targets = targets; self.ranges = ranges
        self.dataset = dataset; self.synth_cfg = synth_cfg; self.seed = seed; self.limit = limit
        self.fixed = deepcopy(fixed); self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            found = {}
            for key, column in self.targets.items():
                if self._cancelled: raise TuningCancelled
                found[key] = tune_method(self.method, self.ranges, dataset=self.dataset, target_column=column,
                    synth_cfg=self.synth_cfg, seed=self.seed, limit=self.limit,
                    fixed_exponents=self.fixed,
                    progress=lambda d, t, label, elapsed: self.progress.emit(d, t, label, elapsed),
                    cancel=lambda: self._cancelled)
            self.finished_ok.emit(found)
        except TuningCancelled:
            self.failed.emit("Подбор остановлен пользователем после завершения текущего обучения")
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


def merge_tuned_results(target_results, tuning_results):
    """Merge target runs while retaining each target's selected configuration."""
    merged = None
    configs = {}
    for key, one in target_results.items():
        configs[key] = deepcopy(one.metadata.get("model_config", {}))
        if merged is None:
            merged = one
            continue
        merged.metrics.update(one.metrics)
        merged.predictions.update(one.predictions)
        merged.formulas.update(one.formulas)
        merged.fold_rmse.update(one.fold_rmse)
        for field in ("targets", "per_target"):
            merged.metadata.setdefault(field, {}).update(one.metadata.get(field, {}))
        for field in ("real_rows", "synthetic_rows", "groups"):
            merged.metadata[field] = max(merged.metadata.get(field, 0), one.metadata.get(field, 0))
    if merged is None:
        raise ValueError("Подбор не вернул результатов")
    merged.metadata["model_config"] = configs
    merged.metadata["model_config_by_target"] = deepcopy(configs)
    merged.metadata["tuning"] = {
        key: {"best_parameters": value.best_parameters,
              "selection_metrics": value.selection_metrics,
              "independent_metrics": value.independent_metrics,
              "combinations": value.combinations,
              "elapsed_seconds": value.elapsed_seconds,
              "history": value.history}
        for key, value in tuning_results.items()
    }
    return merged


class FinalTuneWorker(QThread):
    """Run selected configurations and merge each target in the worker thread."""
    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, method, tuning_results, dataset, synth_cfg, seed, fixed=None):
        super().__init__()
        self.method = method
        self.tuning_results = tuning_results
        self.dataset = dataset
        self.synth_cfg = synth_cfg
        self.seed = seed
        self.fixed = deepcopy(fixed)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            target_results = {}
            total = len(self.tuning_results)
            for index, (key, tuning) in enumerate(self.tuning_results.items(), 1):
                if self._cancelled:
                    raise TuningCancelled
                target = self.dataset.schema.targets[key]
                fit_name = f"{self.method}_fixed" if self.fixed and self.method in BIO_METHOD_NAMES else self.method
                one = run([fit_name], dataset=self.dataset, targets={key: target},
                          synth_cfg=self.synth_cfg, seed=self.seed,
                          model_parameters={self.method: tuning.best_parameters},
                          fixed_exponents=self.fixed,
                          cancel=lambda: self._cancelled,
                          progress=lambda d, t, label: self.progress.emit(
                              (index - 1) * max(t, 1) + d, max(total * max(t, 1), 1), label))
                target_results[key] = one
                self.progress.emit(index, total, f"Итоговое обучение: {key}")
            merged = merge_tuned_results(target_results, self.tuning_results)
            self.finished_ok.emit(merged)
        except TuningCancelled:
            self.failed.emit("Итоговое обучение остановлено пользователем")
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Вклад двутавра Qдв — ML и биоинспирированная оптимизация")
        self.resize(1220, 760)
        self._worker = None
        self._tune_worker = None
        self._final_tune_worker = None
        self._last_result = None
        self._export_dir = cfg.RESULTS_DIR
        self._dataset = load_dataset_bundle(cfg.DATA_PATH)
        self._build_ui()

    def _build_ui(self):
        dataset_controls = QWidget()
        dataset_layout = QVBoxLayout(dataset_controls)
        controls = QWidget()
        col = QVBoxLayout(controls)

        self._dataset_panel = DatasetPanel(self._dataset)
        self._dataset_panel.schema_edited.connect(self._refresh_dataset_controls)
        self._dataset_panel.dataset_changed.connect(lambda ds: setattr(self, "_dataset", ds))
        self._dataset_panel.file_loaded.connect(lambda legacy: self._synth_cb.setChecked(legacy))
        self._dataset_panel.message.connect(lambda msg: self.statusBar().showMessage(msg))
        dataset_layout.addWidget(self._dataset_panel)

        self._training_dataset_info = QLabel()
        self._training_dataset_info.setTextFormat(Qt.TextFormat.PlainText)
        self._training_dataset_info.setWordWrap(True)
        col.addWidget(self._training_dataset_info)

        tgt_box = QGroupBox("Целевая величина")
        tl = QVBoxLayout(tgt_box)
        self._target_boxes = {}
        self._target_layout = tl
        col.addWidget(tgt_box)

        m_box = QGroupBox("Методы (можно несколько)")
        ml = QVBoxLayout(m_box)
        self._selected_method_count = QLabel("Выбрано методов: 0")
        ml.addWidget(self._selected_method_count)
        self._only_method_btn = QPushButton("Выбрать только этот метод")
        self._only_method_btn.setToolTip("Выберите строку метода в списке, затем нажмите эту кнопку")
        self._only_method_btn.clicked.connect(self._select_only_current_method)
        ml.addWidget(self._only_method_btn)
        self._method_tree = QTreeWidget()
        self._method_tree.setHeaderHidden(True)
        self._method_tree.setIndentation(14)

        by_group = {}
        for name in available_models():
            by_group.setdefault(model_class(name).group, []).append(name)
        groups_in_order = GROUP_ORDER + [g for g in by_group if g not in GROUP_ORDER]

        first_item = None
        first_group_item = None
        for group in groups_in_order:
            names = by_group.get(group)
            if not names:
                continue
            group_item = QTreeWidgetItem([f"{GROUP_LABELS.get(group, group)} ({len(names)})"])
            font = group_item.font(0)
            font.setBold(True)
            group_item.setFont(0, font)
            self._method_tree.addTopLevelItem(group_item)
            for name in names:
                item = QTreeWidgetItem([method_label(name)])
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(0, Qt.CheckState.Unchecked)
                item.setData(0, Qt.ItemDataRole.UserRole, name)
                group_item.addChild(item)
                if first_item is None:
                    first_item = item
                    first_group_item = group_item
        if first_group_item is not None:
            self._method_tree.expandItem(first_group_item)
        ml.addWidget(self._method_tree)
        col.addWidget(m_box, stretch=1)

        parameter_section = CollapsibleSection("Параметры методов")
        self._parameter_section = parameter_section
        self._parameters = MethodParameters(available_models())
        parameter_section.layout_body().addWidget(self._parameters)
        seed_row = QHBoxLayout()
        seed_row.addWidget(QLabel("Seed запуска:"))
        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(0, 2147483647)
        self._seed_spin.setValue(cfg.SEED)
        seed_row.addWidget(self._seed_spin)
        parameter_section.layout_body().addLayout(seed_row)
        col.addWidget(parameter_section)

        self._fix_section = CollapsibleSection("Фиксация показателей степени (bio, LS, TRF)")
        note = QLabel("Значения ниже применяются только к тем bio_*-методам, что отмечены "
                       "галочкой «+ фикс.», а также к выбранным LS/TRF. Обычная (свободная) версия при этом остаётся "
                       "в прогоне, обе строки можно сравнить в результатах.")
        note.setWordWrap(True)
        self._fix_section.layout_body().addWidget(note)
        self._fix_rows = {}
        self._fix_features = QWidget()
        self._fix_features_layout = QVBoxLayout(self._fix_features)
        self._fix_section.layout_body().addWidget(self._fix_features)

        twin_label = QLabel("Прогнать зафиксированную версию рядом с обычной:")
        twin_label.setWordWrap(True)
        self._fix_section.layout_body().addWidget(twin_label)
        self._fix_twin_container = QWidget()
        self._fix_twin_layout = QVBoxLayout(self._fix_twin_container)
        self._fix_twin_layout.setContentsMargins(0, 0, 0, 0)
        self._fix_section.layout_body().addWidget(self._fix_twin_container)
        self._fix_twin_checks = {}

        self._fix_section.set_open(True)
        col.addWidget(self._fix_section)

        self._method_tree.itemChanged.connect(self._on_method_check_changed)
        self._method_tree.itemPressed.connect(self._on_tree_item_pressed)
        self._method_tree.itemClicked.connect(self._on_tree_item_clicked)
        self._on_method_check_changed()
        self._refresh_fix_summary()

        self._synth_section = CollapsibleSection("Синтез образцов")
        self._synth_cb = QCheckBox("Включить синтез")
        self._synth_cb.setChecked(cfg.SYNTH["enabled"])
        self._synth_cb.toggled.connect(self._refresh_synth_summary)
        self._synth_section.layout_body().addWidget(self._synth_cb)
        srow = QHBoxLayout()
        srow.addWidget(QLabel("Копий каждой строки:"))
        self._samples_spin = QSpinBox()
        self._samples_spin.setRange(0, 500)
        self._samples_spin.setValue(cfg.SYNTH["samples_per_profile"])
        self._samples_spin.valueChanged.connect(self._refresh_synth_summary)
        srow.addWidget(self._samples_spin)
        self._synth_section.layout_body().addLayout(srow)
        col.addWidget(self._synth_section)
        self._refresh_synth_summary()

        self._run_btn = QPushButton("▶  Запустить")
        self._run_btn.clicked.connect(self._on_run)
        self._progress = QProgressBar()
        self._stop_btn = QPushButton("■  Остановить")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop_current)

        self._export_mode = QComboBox()
        self._export_mode.addItem("Сохранить всё (Excel, CSV, PNG, JSON)", False)
        self._export_mode.addItem("Сохранить только Excel", True)
        self._export_mode.setToolTip("Выберите состав файлов для экспорта")
        self._export_btn = QPushButton("💾  Экспорт…")
        self._export_btn.setEnabled(False)
        self._export_btn.clicked.connect(self._on_export)

        self._control_tabs = QTabWidget()
        for title, page in (("Датасет и разметка", dataset_controls), ("Обучение", controls)):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidget(page)
            self._control_tabs.addTab(scroll, title)

        sidebar = QWidget()
        sidebar.setMinimumWidth(330)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.addWidget(self._control_tabs, 1)
        actions = QWidget()
        actions_layout = QVBoxLayout(actions)
        actions_layout.addWidget(self._run_btn)
        actions_layout.addWidget(self._progress)
        actions_layout.addWidget(self._stop_btn)
        actions_layout.addWidget(self._export_mode)
        actions_layout.addWidget(self._export_btn)
        sidebar_layout.addWidget(actions)

        self._results = QTabWidget()
        placeholder = QLabel("Выберите методы и цели, затем «Запустить».")
        placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._results.addTab(placeholder, "Результаты")
        self._results.addTab(self._build_help_tab(), "Помощь")

        splitter = QSplitter()
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(sidebar)
        splitter.addWidget(self._results)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([430, 790])
        self.setCentralWidget(splitter)
        self.statusBar().showMessage("Готов")
        self._refresh_dataset_controls(self._dataset.schema)

    def _selected_targets(self):
        return {k: self._dataset.schema.targets[k] for k, cb in self._target_boxes.items()
                if cb.isChecked()}

    def _refresh_dataset_controls(self, schema):
        source = self._dataset.source
        summary = source.name if source else "Текущий датасет"
        if schema.name:
            summary += f" · {schema.name}"
        self._training_dataset_info.setText(
            f"{summary}\nПризнаков: {len(schema.features)} · целей: {len(schema.targets)}")
        selected = {k: cb.isChecked() for k, cb in self._target_boxes.items()}
        while self._target_layout.count():
            old = self._target_layout.takeAt(0).widget()
            old.setParent(None)
            old.deleteLater()
        self._target_boxes = {}
        for key in schema.targets:
            cb = QCheckBox(target_label(key))
            cb.setChecked(selected.get(key, True))
            self._target_boxes[key] = cb
            self._target_layout.addWidget(cb)
        previous = {n: (cb.isChecked(), spin.value()) for n, (cb, spin) in self._fix_rows.items()}
        while self._fix_features_layout.count():
            old = self._fix_features_layout.takeAt(0).widget()
            old.setParent(None)
            old.deleteLater()
        self._fix_rows = {}
        for name in schema.features:
            spec = schema.spec(name)
            holder = QWidget()
            row = QHBoxLayout(holder)
            cb = QCheckBox(spec.display_name or name)
            spin = QDoubleSpinBox()
            spin.setRange(-5, 5)
            spin.setSingleStep(0.5)
            checked, value = previous.get(name, (False, 0.0))
            cb.setChecked(checked)
            spin.setValue(value)
            spin.setEnabled(checked)
            cb.toggled.connect(spin.setEnabled)
            cb.toggled.connect(self._refresh_fix_summary)
            spin.valueChanged.connect(self._refresh_fix_summary)
            row.addWidget(cb)
            row.addWidget(spin)
            self._fix_features_layout.addWidget(holder)
            self._fix_rows[name] = (cb, spin)
        self._refresh_fix_summary()

    def _selected_methods(self):
        names = []
        root = self._method_tree.invisibleRootItem()
        for gi in range(root.childCount()):
            group_item = root.child(gi)
            for ci in range(group_item.childCount()):
                item = group_item.child(ci)
                if item.checkState(0) == Qt.CheckState.Checked:
                    names.append(item.data(0, Qt.ItemDataRole.UserRole))
        return names

    def _on_tree_item_pressed(self, item, _column):
        self._pressed_check_state = (item, item.checkState(0))

    def _on_tree_item_clicked(self, item, _column):
        if item.parent() is None:
            return
        pressed = getattr(self, "_pressed_check_state", None)
        if pressed is not None and pressed[0] is item and item.checkState(0) == pressed[1]:
            item.setCheckState(0, Qt.CheckState.Unchecked if pressed[1] == Qt.CheckState.Checked
                               else Qt.CheckState.Checked)
        self._pressed_check_state = None
        self._parameters.methods.setCurrentIndex(
            self._parameters.methods.findData(item.data(0, Qt.ItemDataRole.UserRole)))

    def _select_only_current_method(self):
        selected = self._method_tree.currentItem()
        if selected is None or selected.parent() is None:
            self.statusBar().showMessage("Сначала выберите строку метода")
            return
        root = self._method_tree.invisibleRootItem()
        self._method_tree.blockSignals(True)
        try:
            for gi in range(root.childCount()):
                group = root.child(gi)
                for ci in range(group.childCount()):
                    item = group.child(ci)
                    item.setCheckState(0, Qt.CheckState.Checked if item is selected else Qt.CheckState.Unchecked)
        finally:
            self._method_tree.blockSignals(False)
        self._parameters.methods.setCurrentIndex(
            self._parameters.methods.findData(selected.data(0, Qt.ItemDataRole.UserRole)))
        self._on_method_check_changed()

    def _on_method_check_changed(self, *_args):
        self._selected_method_count.setText(f"Выбрано методов: {len(self._selected_methods())}")
        self._update_fix_box_visibility()

    def _update_fix_box_visibility(self, *_args):
        selected_bio = [n for n in self._selected_methods() if n in BIO_METHOD_NAMES]
        self._fix_section.setVisible(bool(selected_bio) or any(
            n in self._selected_methods() for n in ("log_linear_ls", "log_linear_trf")))
        self._rebuild_fix_twin_rows(selected_bio)

    def _rebuild_fix_twin_rows(self, selected_bio):
        wanted = set(selected_bio)
        existing = set(self._fix_twin_checks)
        for name in existing - wanted:
            cb = self._fix_twin_checks.pop(name)
            self._fix_twin_layout.removeWidget(cb)
            cb.deleteLater()
        for name in wanted - existing:
            cb = QCheckBox(f"+ фикс.: {method_label(name)}")
            self._fix_twin_layout.addWidget(cb)
            self._fix_twin_checks[name] = cb

    def _refresh_fix_summary(self):
        checked = [(name, spin.value()) for name, (cb, spin) in self._fix_rows.items() if cb.isChecked()]
        if not checked:
            summary = "не задано"
        elif len(checked) <= 2:
            summary = " · ".join(f"{name}={v:g}" for name, v in checked)
        else:
            head = " · ".join(f"{name}={v:g}" for name, v in checked[:2])
            summary = f"{head} +{len(checked) - 2}"
        self._fix_section.set_summary(summary)

    def _refresh_synth_summary(self):
        if self._synth_cb.isChecked():
            self._synth_section.set_summary(f"вкл · {self._samples_spin.value()}/профиль")
        else:
            self._synth_section.set_summary("выкл")

    def _build_help_tab(self):
        label = QLabel(HELP_HTML)
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignTop)
        label.setTextFormat(Qt.TextFormat.RichText)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(label)
        return scroll

    def _fixed_exponents(self):
        fixed = {}
        for feat_name, (cb, spin) in self._fix_rows.items():
            if cb.isChecked():
                fixed[feat_name] = spin.value()
        return fixed

    def _apply_fixation(self, methods, fixed_exponents):
        if not fixed_exponents:
            return methods, {}
        extra = []
        factories = {}
        for name, cb in self._fix_twin_checks.items():
            if not cb.isChecked() or name not in methods:
                continue
            opt_name = name[len("bio_"):]
            fixed_name = f"bio_{opt_name}_fixed"
            factories[fixed_name] = _fixed_bio_class(opt_name, fixed_exponents)
            extra.append(fixed_name)
        return methods + extra, factories

    def _on_run(self):
        methods = self._selected_methods()
        if not methods:
            self._control_tabs.setCurrentIndex(1)
            self.statusBar().showMessage("Выберите хотя бы один метод")
            QMessageBox.warning(self, "Метод не выбран", "Выберите хотя бы один метод")
            return
        if not self._dataset_panel.apply_roles():
            self._control_tabs.setCurrentIndex(0)
            return
        targets = self._selected_targets()
        if not targets:
            self._control_tabs.setCurrentIndex(1)
            self.statusBar().showMessage("Выберите хотя бы одну цель")
            return

        try:
            if self._parameters.tune_mode.isChecked():
                if len(methods) != 1:
                    selected = ", ".join(method_label(name) for name in methods)
                    raise ValueError(f"Для подбора выберите один метод. Сейчас выбраны: {selected}")
                method_index = self._parameters.methods.findData(methods[0])
                if self._parameters.methods.currentIndex() != method_index:
                    self._parameters.methods.setCurrentIndex(method_index)
                tuning = self._parameters.tuning_snapshot(methods)
                parameters = {}
            else:
                parameters = self._parameters.snapshot(methods)
                tuning = {}
        except ValueError as exc:
            self._control_tabs.setCurrentIndex(1)
            self._parameter_section.set_open(True)
            QMessageBox.warning(self, "Ошибка параметров", str(exc))
            return
        fixed = self._fixed_exponents()
        tune_fixed = (fixed if tuning and methods[0] in BIO_METHOD_NAMES
                      and self._fix_twin_checks.get(methods[0]) is not None
                      and self._fix_twin_checks[methods[0]].isChecked() else None)
        methods, factories = self._apply_fixation(methods, fixed)

        synth_cfg = dict(cfg.SYNTH)
        synth_cfg["noise"] = self._dataset.schema.noise
        synth_cfg["enabled"] = self._synth_cb.isChecked()
        synth_cfg["samples_per_profile"] = self._samples_spin.value()

        self._run_btn.setEnabled(False); self._stop_btn.setEnabled(True)
        if tuning:
            method = next(iter(tuning))
            count = 1
            for values in tuning[method].values(): count *= len(values)
            if count > self._parameters.tune_limit.value():
                QMessageBox.warning(self, "Слишком много комбинаций", f"Диапазон содержит {count}, лимит — {self._parameters.tune_limit.value()}.")
                self._run_btn.setEnabled(True); self._stop_btn.setEnabled(False); return
            self._progress.setRange(0, count); self._progress.setValue(0)
            self.statusBar().showMessage(f"Подбор: проверок до старта — {count}")
            snapshot = Dataset(self._dataset.frame.copy(), deepcopy(self._dataset.schema), self._dataset.source, deepcopy(self._dataset.export_context))
            self._tune_worker = TuneWorker(method, targets, tuning[method], snapshot, synth_cfg,
                                           self._seed_spin.value(), self._parameters.tune_limit.value(), fixed=tune_fixed)
            self._tune_worker.progress.connect(self._on_tune_progress); self._tune_worker.finished_ok.connect(self._on_tune_done); self._tune_worker.failed.connect(self._on_failed); self._tune_worker.finished.connect(self._on_tune_thread_finished); self._tune_worker.start(); return
        self._progress.setRange(0, 0)
        self.statusBar().showMessage("Запуск…")

        snapshot = Dataset(self._dataset.frame.copy(), deepcopy(self._dataset.schema), self._dataset.source,
                           deepcopy(self._dataset.export_context))
        self._worker = RunWorker(methods, targets, synth_cfg, snapshot, factories,
                                 parameters, self._seed_spin.value(), fixed)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, done, total, label):
        self._progress.setRange(0, total)
        self._progress.setValue(done)
        self.statusBar().showMessage(f"[{done}/{total}] {label}")

    def _on_tune_progress(self, done, total, label, elapsed):
        self._progress.setRange(0, total); self._progress.setValue(done)
        remaining = max(total - done, 0); eta = (elapsed / done * remaining) if done else 0
        self.statusBar().showMessage(f"[{done}/{total}] {label} · осталось примерно {eta:.0f} с")

    def _on_tune_done(self, tuning_results):
        worker = self._tune_worker
        if worker is None:
            self._on_failed("Подбор завершён без рабочего потока")
            return
        # Final fitting is deliberately delegated to another worker: run() can
        # include expensive LOGO folds and must never execute in the GUI thread.
        method = worker.method
        self._progress.setRange(0, max(len(tuning_results), 1))
        self._progress.setValue(0)
        self.statusBar().showMessage("Подбор завершён, выполняется итоговое обучение…")
        self._final_tune_worker = FinalTuneWorker(
            method, tuning_results, worker.dataset, worker.synth_cfg, worker.seed,
            fixed=worker.fixed,
        )
        self._final_tune_worker.progress.connect(self._on_progress)
        self._final_tune_worker.finished_ok.connect(self._on_final_tune_done)
        self._final_tune_worker.failed.connect(self._on_failed)
        self._final_tune_worker.finished.connect(self._on_final_tune_thread_finished)
        self._final_tune_worker.start()

    def _on_tune_thread_finished(self):
        worker = self._tune_worker
        if worker is not None:
            worker.deleteLater()
            self._tune_worker = None

    def _on_final_tune_done(self, result):
        self._on_done(result)

    def _on_final_tune_thread_finished(self):
        worker = self._final_tune_worker
        if worker is not None:
            worker.deleteLater()
            self._final_tune_worker = None

    def _stop_current(self):
        worker = next((candidate for candidate in (
            self._tune_worker, getattr(self, "_final_tune_worker", None), self._worker)
                       if candidate is not None and candidate.isRunning()), None)
        if worker is not None and worker.isRunning():
            worker.cancel(); self.statusBar().showMessage("Остановка запрошена: текущий шаг будет завершён безопасно…")

    def _on_done(self, result):
        self._run_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._progress.setRange(0, 1)
        self._progress.setValue(1)
        self.statusBar().showMessage("Готово")
        self._last_result = result
        self._export_btn.setEnabled(True)
        self._show_results(result)

    def _on_failed(self, msg):
        self._run_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        if getattr(self, "_final_tune_worker", None) is not None and not self._final_tune_worker.isRunning():
            self._final_tune_worker.deleteLater()
            self._final_tune_worker = None
        self._progress.setRange(0, 1)
        self._progress.setValue(0)
        self.statusBar().showMessage(f"Ошибка: {msg}")
        QMessageBox.warning(self, "Ошибка расчёта", msg)

    def _on_export(self):
        if self._last_result is None:
            return
        directory = QFileDialog.getExistingDirectory(
            self, "Выберите папку для экспорта", str(self._export_dir),
        )
        if not directory:
            return
        out_dir = Path(directory)
        try:
            if self._export_mode.currentData():
                saved = reporting.export_results(self._last_result, out_dir, excel_only=True)
            else:
                saved = reporting.export_results(self._last_result, out_dir)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Ошибка экспорта", str(exc))
            return
        self._export_dir = out_dir
        self.statusBar().showMessage(f"Сохранено в {out_dir}: {len(saved)} файлов")

    def _show_results(self, result):
        self._results.clear()
        for tkey, table in result.metrics.items():
            if table.empty: continue
            tab = QWidget()
            layout = QVBoxLayout(tab)
            tuning = result.metadata.get("tuning", {}).get(tkey)
            if tuning:
                best = QLabel(
                    "Подбор завершён. Лучшие параметры: "
                    + ", ".join(f"{k}={v}" for k, v in tuning["best_parameters"].items())
                    + f"\nПроверено комбинаций: {tuning['combinations']} · время: {tuning['elapsed_seconds']:.1f} с"
                    + "\nВыбор (LOGO): " + ", ".join(f"{k}={v:.4g}" for k, v in tuning["selection_metrics"].items())
                    + "\nНезависимая вложенная LOGO: " + ", ".join(f"{k}={v:.4g}" for k, v in tuning["independent_metrics"].items())
                )
                best.setWordWrap(True); layout.addWidget(best)
            layout.addWidget(self._metrics_table(table))
            notes = reporting.model_notes(result, tkey)
            if notes:
                label = QLabel("\n".join(notes))
                label.setWordWrap(True)
                layout.addWidget(label)
            figs = QTabWidget()
            figs.addTab(self._prediction_tab(result, tkey), "Предсказание / RMSE")
            fold = reporting.build_fold_rmse_figure(result, tkey)
            if fold is not None: figs.addTab(self._canvas(fold), "По профилям")
            layout.addWidget(figs, stretch=1)
            self._results.addTab(tab, target_label(tkey))

        if any(result.formulas.values()):
            fig = reporting.build_formulas_figure(result)
            canvas = self._canvas(fig)
            canvas.setMinimumSize(canvas.sizeHint())
            scroll = QScrollArea()
            scroll.setWidgetResizable(False)
            scroll.setWidget(canvas)
            self._results.addTab(scroll, "Формулы")

        self._results.addTab(self._build_help_tab(), "Помощь")

    def _metrics_table(self, df):
        disp = df.round(3)
        table = QTableWidget(len(disp.index), len(disp.columns))
        table.setHorizontalHeaderLabels([str(c) for c in disp.columns])
        table.setVerticalHeaderLabels([method_label(m) for m in disp.index])
        for i, (_, values) in enumerate(disp.iterrows()):
            for j, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                table.setItem(i, j, item)
        table.resizeColumnsToContents()
        table.setMaximumHeight(46 + 30 * len(disp.index))
        return table

    def _canvas(self, fig):
        return FigureCanvasQTAgg(fig)

    def _prediction_tab(self, result, tkey):
        container = QWidget()
        v = QVBoxLayout(container)

        metrics_df = result.metrics.get(tkey)
        model_names = list(metrics_df.index) if metrics_df is not None else []
        default_model = (metrics_df["RMSE"].idxmin()
                         if metrics_df is not None and not metrics_df.empty else None)

        combo = QComboBox()
        for name in model_names:
            combo.addItem(method_label(name), name)
        if default_model in model_names:
            combo.setCurrentIndex(model_names.index(default_model))

        v.addWidget(combo)
        canvas_holder = QVBoxLayout()
        v.addLayout(canvas_holder)

        state = {"canvas": None, "fig": None}

        def rebuild(model_name):
            if state["canvas"] is not None:
                canvas_holder.removeWidget(state["canvas"])
                state["canvas"].deleteLater()
            if state["fig"] is not None:
                plt.close(state["fig"])
            fig = reporting.build_comparison_figure(result, tkey, scatter_model=model_name)
            canvas = self._canvas(fig)
            canvas_holder.addWidget(canvas)
            state["canvas"] = canvas
            state["fig"] = fig

        combo.currentIndexChanged.connect(lambda i: rebuild(combo.itemData(i)))
        rebuild(default_model)

        return container


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
