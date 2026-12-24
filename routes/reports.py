from html import escape
from io import BytesIO
from pathlib import Path

from flask import Blueprint, current_app, render_template, request, send_file
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from ml.prediction_engine import load_engine
from services.analytics_engine import analytics_summary
from services.column_detection import detect_column_profile
from services.equipment_health import calculate_dynamic_health
from services.maintenance_engine_v2 import maintenance_recommendations
from services.active_dataset import get_active_dataset


bp = Blueprint('reports', __name__)


def _report_table(headers, rows, styles, col_widths=None):
    cell_style = styles['ReportCell']
    header_style = styles['ReportHeader']
    data = [
        [Paragraph(escape(str(value)), header_style) for value in headers],
        *[
            [Paragraph(escape(str(value)), cell_style) for value in row]
            for row in rows
        ],
    ]
    table = Table(data, colWidths=col_widths, repeatRows=1, hAlign='LEFT')
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#142338')),
        ('GRID', (0, 0), (-1, -1), 0.35, colors.HexColor('#D8E1E8')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#E7F0F7')]),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 5),
        ('RIGHTPADDING', (0, 0), (-1, -1), 5),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    return table


def _machine_health_chart(health_rows):
    chart_rows = health_rows[:12]
    chart_height = max(150, 25 * len(chart_rows) + 35)
    drawing = Drawing(520, chart_height)
    chart = HorizontalBarChart()
    chart.x = 145
    chart.y = 20
    chart.width = 355
    chart.height = chart_height - 35
    chart.data = [tuple(float(row['health_score']) for row in chart_rows)]
    chart.categoryAxis.categoryNames = [
        str(row['machine_name'])[:24] for row in chart_rows
    ]
    chart.categoryAxis.labels.fontSize = 7
    chart.categoryAxis.labels.boxAnchor = 'e'
    chart.categoryAxis.labels.dx = -4
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 100
    chart.valueAxis.valueStep = 20
    chart.bars[0].fillColor = colors.HexColor('#2878B5')
    drawing.add(chart)
    return drawing


@bp.get('/reports')
def reports():
    df, active = get_active_dataset()
    profile = active.get('profile') or detect_column_profile(df)
    machines = []
    machine_id = profile.get('machine_id')
    if machine_id and machine_id in df.columns:
        machine_name = profile.get('machine_name')
        for value in df[machine_id].dropna().drop_duplicates():
            label = str(value)
            if machine_name and machine_name in df.columns:
                names = df[df[machine_id].astype(str) == str(value)][machine_name].dropna().astype(str).unique().tolist()
                if len(names) == 1:
                    label = f'{names[0]} ({value})'
            machines.append({'value': str(value), 'label': label})
    return render_template('reports.html', page='Reports & Insights', machines=machines)


@bp.get('/reports/pdf')
def pdf_report():
    df, active = get_active_dataset()
    profile = active.get('profile') or detect_column_profile(df)
    summary = analytics_summary(df, profile)
    health_rows, health_note = calculate_dynamic_health(df, profile)
    processed_folder = Path(current_app.config['PROCESSED_FOLDER'])
    engine_path = (
        processed_folder / active['id'] / 'prediction_engine.joblib'
        if active.get('id')
        else None
    )
    artifact = load_engine(engine_path) if engine_path and engine_path.exists() else None
    recommendations = maintenance_recommendations(
        df,
        profile,
        engine_path if engine_path and engine_path.exists() else None,
    )

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=35,
        rightMargin=35,
        topMargin=36,
        bottomMargin=36,
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name='ReportCell',
        parent=styles['BodyText'],
        fontSize=7,
        leading=9,
    ))
    styles.add(ParagraphStyle(
        name='ReportHeader',
        parent=styles['BodyText'],
        fontName='Helvetica-Bold',
        fontSize=7,
        leading=9,
        textColor=colors.white,
    ))
    source = (
        f"Uploaded dataset: {active['filename']}"
        if active['uploaded']
        else 'Synthetic demo dataset - not factory measurements.'
    )
    story = [
        Paragraph('Predictive Maintenance Report', styles['Title']),
        Paragraph(escape(source), styles['Normal']),
        Spacer(1, 14),
        Paragraph('Executive Summary', styles['Heading2']),
        _report_table(
            ['Metric', 'Value'],
            [
                ('Rows', summary['rows']),
                ('Equipment IDs', summary['total_equipment']),
                ('Failure records', summary['failure_records']),
                ('Failure rate (%)', summary['failure_rate'] if summary['failure_rate'] is not None else 'Not available'),
                ('Total downtime (hours)', summary['total_downtime'] if summary['total_downtime'] is not None else 'Not available'),
                ('Average downtime (hours)', summary['average_downtime'] if summary['average_downtime'] is not None else 'Not available'),
            ],
            styles,
            col_widths=[250, 260],
        ),
        Spacer(1, 14),
        Paragraph('Machine Health Analysis', styles['Heading2']),
    ]
    if health_rows:
        story.extend([
            Paragraph(escape(health_note), styles['BodyText']),
            Spacer(1, 6),
            _machine_health_chart(health_rows),
            Spacer(1, 8),
            _report_table(
                ['Machine', 'Health', 'Status', 'Condition', 'Recommended action'],
                [
                    (
                        row['machine_name'],
                        f"{row['health_score']}%",
                        row['status'],
                        row['condition'],
                        row['recommended_action'],
                    )
                    for row in health_rows[:40]
                ],
                styles,
                col_widths=[75, 42, 50, 135, 208],
            ),
        ])
    else:
        story.append(Paragraph(
            'Machine health could not be calculated because a machine ID was not detected.',
            styles['BodyText'],
        ))

    story.extend([PageBreak(), Paragraph('Failure Prediction Results', styles['Heading2'])])
    if artifact is None:
        story.append(Paragraph(
            'No trained model artifact is available for this dataset. Prediction metrics and machine-level risk estimates are not available.',
            styles['BodyText'],
        ))
    elif artifact.get('mode') == 'supervised':
        best = artifact.get('best') or {}
        story.append(Paragraph(
            f"Target: {escape(str(artifact.get('target') or 'Not recorded'))} | "
            f"Selected model: {escape(str(best.get('model') or 'Not recorded'))} | "
            f"Validation: {escape(str(artifact.get('split_method') or 'Not recorded'))}",
            styles['BodyText'],
        ))
        story.append(Spacer(1, 6))
        story.append(_report_table(
            ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'],
            [[best.get(key, 'Not available') for key in ('accuracy', 'precision', 'recall', 'f1', 'roc_auc')]],
            styles,
        ))
        confusion = artifact.get('confusion_matrix')
        if confusion:
            story.extend([
                Spacer(1, 8),
                Paragraph('Confusion Matrix', styles['Heading3']),
                _report_table(
                    ['Actual / Predicted', 'Normal', 'Failure'],
                    [
                        ('Normal', *confusion[0]),
                        ('Failure', *confusion[1]),
                    ],
                    styles,
                    col_widths=[190, 160, 160],
                ),
            ])
        predictions = artifact.get('machine_predictions') or []
        if predictions:
            story.extend([
                Spacer(1, 8),
                Paragraph('Machine-level failure estimates (first 25)', styles['Heading3']),
                _report_table(
                    ['Machine', 'Prediction', 'Failure risk', 'Risk category'],
                    [
                        (
                            row.get('machine_id', 'Unknown'),
                            row.get('prediction', 'Not available'),
                            f"{float(row['failure_risk']):.1%}" if row.get('failure_risk') is not None else 'Not available',
                            row.get('risk_category', 'Not available'),
                        )
                        for row in predictions[:25]
                    ],
                    styles,
                    col_widths=[130, 100, 100, 180],
                ),
            ])
    else:
        comparisons = artifact.get('comparison') or []
        anomaly_rows = artifact.get('anomaly_rows') or []
        anomalous = sum(row.get('isolation_flag') == 'Anomalous pattern' for row in anomaly_rows)
        story.append(Paragraph(
            'The stored analysis is unsupervised. Anomaly indicators are statistical patterns, not verified failure probabilities.',
            styles['BodyText'],
        ))
        story.extend([
            Spacer(1, 6),
            _report_table(
                ['Analysis', 'Anomalies', 'Clusters', 'Records'],
                [
                    (
                        row.get('model', 'Not available'),
                        row.get('anomalies', anomalous),
                        row.get('cluster_count', row.get('clusters', 'Not available')),
                        row.get('sample_count', len(df)),
                    )
                    for row in comparisons
                ] or [('No stored analysis', anomalous, 'Not available', len(df))],
                styles,
            ),
        ])

    story.extend([Spacer(1, 16), Paragraph('Maintenance Recommendations', styles['Heading2'])])
    if recommendations:
        story.append(_report_table(
            ['Machine', 'Priority', 'Inspection', 'Corrective action', 'Next maintenance'],
            [
                (
                    row['machine_name'],
                    row['priority'],
                    row['inspection'],
                    row['corrective_action'],
                    row['upcoming_maintenance'] or 'Not provided',
                )
                for row in recommendations[:40]
            ],
            styles,
            col_widths=[70, 48, 150, 175, 67],
        ))
    else:
        story.append(Paragraph(
            'No machine-wise maintenance recommendations could be calculated from the available data.',
            styles['BodyText'],
        ))

    document.build(story)
    buffer.seek(0)
    return send_file(
        buffer,
        as_attachment=True,
        download_name='predictive_maintenance_report.pdf',
        mimetype='application/pdf',
    )


@bp.get('/reports/excel')
def excel_report():
    df, active = get_active_dataset()
    summary = analytics_summary(df)
    buffer = BytesIO()
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = 'Executive Summary'
    worksheet.append(['Source', active['filename']])
    worksheet.append(['Metric', 'Value'])
    for row in [
        ('Rows', summary['rows']),
        ('Equipment IDs', summary['total_equipment']),
        ('Failure records', summary['failure_records']),
        ('Failure rate (%)', summary['failure_rate']),
        ('Total downtime (hours)', summary['total_downtime']),
    ]:
        worksheet.append(row)
    for cell in worksheet[1]:
        cell.font = Font(bold=True, color='FFFFFF')
        cell.fill = PatternFill('solid', fgColor='142338')
    raw = workbook.create_sheet('Raw Data')
    for row in [list(df.columns)] + df.astype(object).where(df.notna(), None).values.tolist():
        raw.append(row)
    raw.freeze_panes = 'A2'
    raw.auto_filter.ref = raw.dimensions
    for sheet in workbook:
        for column in sheet.columns:
            letter = column[0].column_letter
            sheet.column_dimensions[letter].width = min(
                28,
                max(12, max(len(str(cell.value or '')) for cell in column) + 2),
            )
    workbook.save(buffer)
    buffer.seek(0)
    return send_file(
        buffer,
        as_attachment=True,
        download_name='predictive_maintenance_report.xlsx',
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    )


@bp.route('/reports/powerpoint', methods=['GET', 'POST'])
def powerpoint_report():
    from services.powerpoint_report import generate_project_pptx

    df, active = get_active_dataset()
    profile = active.get('profile') or detect_column_profile(df)
    report_type = request.values.get('report_type', 'Complete Project Report')
    allowed_types = {
        'Complete Project Report',
        'Machine-wise Report',
        'Equipment Health Report',
        'Failure Analysis Report',
    }
    if report_type not in allowed_types:
        report_type = 'Complete Project Report'
    machine_value = request.values.get('machine') or None
    if report_type != 'Machine-wise Report':
        machine_value = None
    output = generate_project_pptx(df, profile, active, report_type, machine_value)
    safe_type = report_type.lower().replace(' ', '_').replace('-', '')
    return send_file(
        output,
        as_attachment=True,
        download_name=f'predictive_maintenance_{safe_type}.pptx',
        mimetype='application/vnd.openxmlformats-officedocument.presentationml.presentation',
    )
