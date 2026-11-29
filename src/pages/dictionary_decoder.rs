// SPDX-License-Identifier: Apache-2.0

//! Immutable typed dictionaries shared by fallback decoders in the same column chunk.

use super::*;

pub(super) fn new<T: ParquetDataType>(
    source: &LazyParquetPage,
    descriptor: &ColumnDescPtr,
) -> VortexResult<Box<dyn Decoder<T>>>
where
    T::T: Sync,
{
    if source.shared.dictionary_table.get().is_none() {
        let page = source.page()?;
        // Decompression finishes before taking the same page's initialization lock.
        let _initializing = source.shared.initialized.lock();
        if source.shared.dictionary_table.get().is_none() {
            let count = usize::try_from(page.num_values())?;
            let mut decoder = get_decoder::<T>(Arc::clone(descriptor), Encoding::PLAIN)
                .map_err(|e| vortex_err!("failed to construct dictionary values decoder: {e}"))?;
            decoder
                .set_data(page.buffer().clone(), count)
                .map_err(|e| vortex_err!("failed to initialize dictionary values: {e}"))?;
            let mut values = vec![T::T::default(); count];
            let got = decoder
                .get(&mut values)
                .map_err(|e| vortex_err!("failed to decode dictionary: {e}"))?;
            vortex_ensure!(got == count, "truncated dictionary values");
            drop(source.shared.dictionary_table.set(Arc::new(values)));
        }
    }
    let values = Arc::clone(
        source
            .shared
            .dictionary_table
            .get()
            .ok_or_else(|| vortex_err!("dictionary table publication"))?,
    )
    .downcast::<Vec<T::T>>()
    .map_err(|_| vortex_err!("dictionary decoder physical type mismatch"))?;
    Ok(Box::new(SharedDictionary::<T> {
        values,
        codes: None,
        remaining: 0,
    }))
}

struct SharedDictionary<T: ParquetDataType> {
    values: Arc<Vec<T::T>>,
    codes: Option<RleDecoder>,
    remaining: usize,
}
impl<T: ParquetDataType> Decoder<T> for SharedDictionary<T>
where
    T::T: Sync,
{
    fn set_data(&mut self, data: Bytes, count: usize) -> parquet::errors::Result<()> {
        let Some((&width, _)) = data.split_first() else {
            return Err(parquet::errors::ParquetError::General(
                "dictionary code stream has no width".into(),
            ));
        };
        if width > 32 {
            return Err(parquet::errors::ParquetError::General(
                "dictionary code width exceeds32".into(),
            ));
        }
        let mut decoder = RleDecoder::new(width);
        decoder.set_data(data.slice(1..))?;
        self.codes = Some(decoder);
        self.remaining = count;
        Ok(())
    }
    fn get(&mut self, output: &mut [T::T]) -> parquet::errors::Result<usize> {
        let count = output.len().min(self.remaining);
        let got = self
            .codes
            .as_mut()
            .ok_or_else(|| {
                parquet::errors::ParquetError::General("missing dictionary codes".into())
            })?
            .get_batch_with_dict(&self.values, output, count)?;
        self.remaining -= got;
        Ok(got)
    }
    fn skip(&mut self, count: usize) -> parquet::errors::Result<usize> {
        let skipped = self
            .codes
            .as_mut()
            .ok_or_else(|| {
                parquet::errors::ParquetError::General("missing dictionary codes".into())
            })?
            .skip(count.min(self.remaining))?;
        self.remaining -= skipped;
        Ok(skipped)
    }
    fn values_left(&self) -> usize {
        self.remaining
    }
    fn encoding(&self) -> Encoding {
        Encoding::RLE_DICTIONARY
    }
}
