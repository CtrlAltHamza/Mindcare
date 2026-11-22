import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import ChatPage from './ChatPage';

test('shows retrieved clinical source tags and crisis helpline cards under assistant replies', async () => {
  const originalFetch = global.fetch;
  global.fetch = jest.fn().mockResolvedValue({
    ok: true,
    json: async () => ({
      status: 'success',
      reply: 'Thank you for sharing this with me.',
      safety_notice: 'Please reach out to someone who can support you now.',
      citations: [
        { document_name: 'phq9_scale.txt', chunk_id: 'phq-1' },
        { document_name: 'gad7_scale.txt', chunk_id: 'gad-1' },
        { document_name: 'dsm5_markers.txt', chunk_id: 'dsm-1' },
        { document_name: 'pakistan_wellness_guide.txt', chunk_id: 'wellness-1' },
      ],
    }),
  });

  render(<ChatPage />);
  fireEvent.change(screen.getByRole('textbox', { name: /message/i }), {
    target: { value: 'I need help right now' },
  });
  fireEvent.click(screen.getByRole('button', { name: /send/i }));

  expect(await screen.findByText('PHQ-9')).toBeInTheDocument();
  expect(screen.getByText('GAD-7')).toBeInTheDocument();
  expect(screen.getByText('DSM-5')).toBeInTheDocument();
  expect(screen.getByText('Pakistan Wellness')).toBeInTheDocument();
  await waitFor(() => expect(screen.getByRole('region', { name: /pakistan crisis helplines/i })).toBeInTheDocument());
  expect(screen.getByRole('link', { name: /Umang 0311-7786264/i })).toHaveAttribute('href', 'tel:03117786264');

  global.fetch = originalFetch;
});
