import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import AssessmentPage from './AssessmentPage';
import { apiRequest } from './AnalysisViewPage';

jest.mock('./AnalysisViewPage', () => ({
  __esModule: true,
  default: () => null,
  API_BASE: 'http://localhost/api',
  analyzeText: jest.fn(),
  apiRequest: jest.fn(),
}));

test('submits all ten PSS responses using the assessment API', async () => {
  apiRequest.mockImplementation((path, body) => {
    if (path === '/health') return Promise.resolve({ status: 'success' });
    if (path === '/assessment') {
      return Promise.resolve({
        status: 'success',
        type: body.type,
        total_score: 16,
        max_score: 40,
        severity: 'Moderate perceived stress',
        percentage: 40,
      });
    }
    return Promise.resolve({});
  });

  const { container } = render(<AssessmentPage />);
  fireEvent.click(screen.getByRole('tab', { name: /clinical scales/i }));
  fireEvent.click(screen.getByRole('tab', { name: 'PSS-10' }));

  expect(container.querySelectorAll('fieldset')).toHaveLength(10);
  for (let index = 0; index < 10; index += 1) {
    fireEvent.click(
      container.querySelector(`input[name="PSS-${index}"][value="0"]`)
    );
  }
  fireEvent.click(screen.getByRole('button', { name: 'Score screening responses' }));

  await waitFor(() => {
    expect(apiRequest).toHaveBeenCalledWith('/assessment', {
      type: 'PSS',
      responses: Array(10).fill(0),
    });
  });
  expect(await screen.findByText(/PSS screening score: 16\/40/)).toBeInTheDocument();
});
