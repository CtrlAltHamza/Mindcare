import { render, screen } from '@testing-library/react';
import { apiRequest } from '../api';
import CounsellorPortalPage from './CounsellorPortalPage';

jest.mock('../api', () => ({
  apiRequest: jest.fn(),
}));

beforeEach(() => {
  apiRequest.mockImplementation((path) => {
    const responses = {
      '/v1/portal/bootstrap?user_id=8': {
        users: [{ id: 4, role: 'student', name: 'Assigned student' }],
        assignments: [{ student_id: 4, counsellor_id: 8, status: 'active' }],
      },
      '/v1/portal/reports?counsellor_id=8': { reports: [] },
      '/v1/portal/appointments?counsellor_id=8': { appointments: [] },
      '/v1/portal/trajectory/4': {
        history: [
          { risk_score: 4, recorded_at: '2026-11-19T10:00:00Z' },
          { risk_score: 6, recorded_at: '2026-11-20T10:00:00Z' },
        ],
        trajectory_forecast: {
          trend_direction: 'DETERIORATING',
          predicted_risk_7d: 7.1,
          early_warning_flag: true,
        },
      },
    };
    return Promise.resolve(responses[path]);
  });
});

test('shows assigned-student trajectory, forecast, and early warning', async () => {
  render(<CounsellorPortalPage profile={{ id: 8, role: 'counsellor' }} />);

  expect(await screen.findByText('DETERIORATING')).toBeInTheDocument();
  expect(screen.getByText('7-day projected risk: 7.1/8')).toBeInTheDocument();
  expect(screen.getByRole('alert')).toHaveTextContent(/Early warning/);
  expect(document.querySelector('.role-portal__trajectory-chart')).toBeInTheDocument();
  expect(apiRequest).toHaveBeenCalledWith('/v1/portal/trajectory/4');
});
