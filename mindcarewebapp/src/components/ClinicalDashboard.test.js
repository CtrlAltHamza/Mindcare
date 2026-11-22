import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import ClinicalDashboard from './ClinicalDashboard';
import { apiRequest } from '../api';

jest.mock('../api', () => ({
  apiRequest: jest.fn(() => Promise.resolve({ status: 'success' })),
}));

test('sends a student clinical report to the portal reports endpoint', async () => {
  const report = {
    fusion: {
      clinical_indicators: {},
      clinical_triage_level: 'LOW_ROUTINE',
    },
    per_modality: {},
    clinical_report: {
      clinical_indicators: { severity_score: 0.1 },
      stepped_care: { tier: 'LOW_ROUTINE', summary: 'Routine supportive follow-up.' },
      clinician_summary_text: 'Observed behavioral indicators are low.',
      observations: [],
    },
  };
  render(
    <ClinicalDashboard
      data={report}
      profile={{ id: 12, role: 'student', name: 'Student' }}
    />
  );

  fireEvent.click(screen.getByRole('button', { name: 'Save & Send to Counsellor' }));

  await waitFor(() => {
    expect(apiRequest).toHaveBeenCalledWith('/v1/portal/reports', {
      student_id: 12,
      report_json: report,
      summary_text: 'Observed behavioral indicators are low.',
    });
  });
  expect(await screen.findByText(/Report saved and sent to your assigned counsellor/)).toBeInTheDocument();
});
