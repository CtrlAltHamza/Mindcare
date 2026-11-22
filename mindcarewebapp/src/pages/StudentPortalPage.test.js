import { fireEvent, render, screen } from '@testing-library/react';
import { apiRequest } from '../api';
import StudentPortalPage from './StudentPortalPage';

jest.mock('../api', () => ({
  apiRequest: jest.fn(),
}));

const portalData = {
  '/v1/portal/bootstrap': {
    users: [
      { id: 4, role: 'student', crisis_locked: false },
      { id: 8, role: 'counsellor', name: 'Assigned counsellor' },
    ],
    assignments: [
      { student_id: 4, counsellor_id: 8, status: 'active' },
    ],
  },
  '/v1/portal/reports': {
    reports: [
      {
        id: 3,
        created_at: '2026-11-20T10:00:00Z',
        risk_level: 4,
        summary_text: 'Reported stress indicators are mild.',
      },
    ],
  },
  '/v1/portal/trajectory/4': {
    history: [
      { risk_score: 3, recorded_at: '2026-11-19T10:00:00Z' },
      { risk_score: 4, recorded_at: '2026-11-20T10:00:00Z' },
    ],
    trajectory_forecast: {
      current_risk: 4,
      predicted_risk_7d: 5.2,
      trend_direction: 'DETERIORATING',
    },
  },
  '/v1/portal/interventions': {
    interventions: [
      {
        id: 5,
        title: 'Weekly check-in',
        goal_text: 'Schedule one supportive conversation.',
        milestone_status: 'in_progress',
      },
    ],
  },
  '/v1/portal/appointments': {
    appointments: [
      {
        id: 6,
        scheduled_for: '2026-12-01T10:00:00Z',
        status: 'requested',
        mode: 'online',
        topic: 'Wellbeing check-in',
      },
    ],
  },
  '/v1/portal/peer-posts': {
    posts: [
      {
        id: 7,
        created_at: '2026-11-20T09:00:00Z',
        content: 'Taking a short study break.',
      },
    ],
  },
};

beforeEach(() => {
  apiRequest.mockImplementation((path) => {
    const endpoint = path.split('?')[0];
    return Promise.resolve(portalData[endpoint]);
  });
});

test('loads student reports and trend, and displays other saved support data', async () => {
  render(<StudentPortalPage profile={{ id: 4, role: 'student' }} />);

  expect(
    await screen.findByText('Reported stress indicators are mild.')
  ).toBeInTheDocument();
  expect(document.querySelector('.role-portal__trajectory-chart')).toBeInTheDocument();
  expect(apiRequest).toHaveBeenCalledWith('/v1/portal/bootstrap?user_id=4');
  expect(apiRequest).toHaveBeenCalledWith('/v1/portal/reports?student_id=4');
  expect(apiRequest).toHaveBeenCalledWith('/v1/portal/trajectory/4');
  expect(await screen.findByText('Personal baseline vs. current indicators')).toBeInTheDocument();
  expect(screen.getByText(/7-day estimate is 5.2 of 8/)).toBeInTheDocument();
  expect(apiRequest).toHaveBeenCalledWith('/v1/portal/interventions?student_id=4');
  expect(apiRequest).toHaveBeenCalledWith('/v1/portal/appointments?student_id=4');
  expect(apiRequest).toHaveBeenCalledWith('/v1/portal/peer-posts');

  fireEvent.click(screen.getByRole('tab', { name: 'Wellness goals' }));
  expect(await screen.findByText('Weekly check-in')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Mark complete' }));
  expect(apiRequest).toHaveBeenCalledWith(
    '/v1/portal/interventions/5',
    { milestone_status: 'completed' },
    { method: 'PATCH' }
  );

  fireEvent.click(screen.getByRole('tab', { name: 'Appointments' }));
  expect(await screen.findByText(/Wellbeing check-in/)).toBeInTheDocument();

  fireEvent.click(screen.getByRole('tab', { name: 'Peer support' }));
  expect(await screen.findByText('Taking a short study break.')).toBeInTheDocument();
});
