import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { AnalysisViewPage } from './AnalysisViewPage';

test('submits journal behavior and completed Stroop latency to the v1 analysis endpoint', async () => {
  const originalFetch = global.fetch;
  global.fetch = jest.fn().mockResolvedValue({
    ok: false,
    json: async () => ({ status: 'error', error: 'captured request' }),
  });

  render(<AnalysisViewPage />);
  const journal = screen.getByRole('textbox', { name: /journal text/i });
  fireEvent.change(journal, { target: { value: 'A short journal entry.' } });
  fireEvent.keyDown(journal, { key: 'a' });
  fireEvent.keyDown(journal, { key: 'Backspace' });

  fireEvent.click(screen.getByRole('button', { name: /interactive stroop color-word/i }));
  fireEvent.click(screen.getByRole('button', { name: /start 30-second test/i }));
  for (let trial = 0; trial < 8; trial += 1) {
    const wordLabel = screen.getByLabelText(/^Word /).getAttribute('aria-label');
    const ink = wordLabel.match(/displayed in (red|blue|green|yellow) ink$/)[1];
    fireEvent.click(screen.getByRole('button', { name: `${ink} ink` }));
  }
  expect(screen.getByText(/Cognitive interference latency:/i)).toBeInTheDocument();

  fireEvent.click(screen.getByRole('button', { name: /analyze check-in/i }));
  await waitFor(() => expect(global.fetch).toHaveBeenCalledTimes(1));

  const [url, options] = global.fetch.mock.calls[0];
  const metrics = JSON.parse(options.body.get('keystroke_metrics'));
  expect(url).toMatch(/\/api\/v1\/analyze$/);
  expect(metrics.wpm).toBeGreaterThan(0);
  expect(metrics.backspace_count).toBe(1);
  expect(metrics.mean_pause_ms).toBeGreaterThanOrEqual(0);
  expect(Number(options.body.get('local_hour'))).toBeGreaterThanOrEqual(0);
  expect(options.body.get('stroop_interference_ms')).not.toBeNull();

  global.fetch = originalFetch;
});

test('loads a demo journal preset and updates live typing metrics', () => {
  render(<AnalysisViewPage />);
  const journal = screen.getByRole('textbox', { name: /journal text/i });

  fireEvent.click(screen.getByRole('button', { name: 'Exam Burnout (Roman Urdu/EN)' }));
  expect(journal.value).toMatch(/Finals aa rahe hain/);
  expect(screen.getByText(/words · 0 WPM/)).toBeInTheDocument();

  fireEvent.keyDown(journal, { key: 'T' });
  fireEvent.change(journal, { target: { value: 'A new sentence with five words' } });
  expect(screen.getByText(/6 words · \d+ WPM/)).toBeInTheDocument();
});
